# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Rollout with huggingface models.
TODO: refactor this class. Currently, it will hang when using FSDP HybridShard. We should actually create a single
GPU model. Then, get full state_dict and bind the state_dict to the single GPU model. Then, use the single GPU model
to perform generation.
"""

import contextlib
import copy

import torch
import torch.distributed
from tensordict import TensorDict
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import AutoModelForCausalLM, GenerationConfig

from verl import DataProto
from verl.utils.torch_functional import get_response_mask
from verl.utils.device import get_device_name, get_torch_device

from .base import BaseRollout

__all__ = ["HFRollout"]


def _clean_param_key(mod_name: str, local_name: str) -> str:
    combined = f"{mod_name}.{local_name}" if mod_name else local_name
    return ".".join(p for p in combined.split(".") if p and p != "_fsdp_wrapped_module")


class HFRollout(BaseRollout):
    def __init__(self, module: nn.Module, config):
        super().__init__()
        self.config = config
        self.module = module
        self._bf16_model: nn.Module = None
        self._bf16_synced: bool = False

    def _get_unwrapped_root(self) -> nn.Module:
        return self.module._fsdp_wrapped_module if isinstance(self.module, FSDP) else self.module

    def _ensure_bf16_model(self) -> nn.Module:
        device = get_torch_device().current_device()
        if self._bf16_model is None:
            src_root = self._get_unwrapped_root()
            cfg = copy.deepcopy(src_root.config)
            cfg.use_cache = True
            attn_impl = getattr(cfg, "_attn_implementation", None) or "sdpa"
            if attn_impl == "flash_attention_2":
                attn_impl = "sdpa"
            self._bf16_model = AutoModelForCausalLM.from_config(
                cfg,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
            self._bf16_model.eval()
        self._bf16_model.to(device=device, dtype=torch.bfloat16)
        return self._bf16_model

    def _sync_bf16_weights(self):
        bf16_model = self._ensure_bf16_model()
        dst_params = dict(bf16_model.named_parameters())
        synced = set()
        if isinstance(self.module, FSDP):
            from torch.distributed.fsdp._runtime_utils import _lazy_init

            # Must lazy-init root FSDP FIRST so child layers get _is_root=False before summoning them individually.
            _lazy_init(self.module, self.module)
            # Walk bottom-up so each child FSDP layer syncs its own params before root.
            fsdp_units = [(name, mod) for name, mod in self.module.named_modules() if isinstance(mod, FSDP)]
            fsdp_units.reverse()
            with torch.no_grad():
                for mod_name, mod in fsdp_units:
                    with FSDP.summon_full_params(mod, writeback=False, recurse=False):
                        inner = mod._fsdp_wrapped_module
                        for local_name, p in inner.named_parameters():
                            key = _clean_param_key(mod_name, local_name)
                            if key in dst_params and key not in synced and p.shape == dst_params[key].shape:
                                dst_params[key].data.copy_(p.data.to(torch.bfloat16))
                                synced.add(key)
        else:
            with torch.no_grad():
                for name, p in self.module.named_parameters():
                    if name in dst_params and p.shape == dst_params[name].shape:
                        dst_params[name].data.copy_(p.data.to(torch.bfloat16))
                        synced.add(name)
        missing = sorted(set(dst_params.keys()) - synced)
        if missing:
            raise RuntimeError(f"HFRollout BF16 weight sync missed {len(missing)} params, e.g. {missing[:5]}")
        bf16_model.eval()
        self._bf16_synced = True
        get_torch_device().empty_cache()

    def prepare_rollout(self):
        if isinstance(self.module, FSDP):
            self._sync_bf16_weights()

    def release_rollout(self):
        self._bf16_synced = False
        if self._bf16_model is not None:
            self._bf16_model.to("cpu")
            get_torch_device().empty_cache()

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        batch_size = prompts.batch.batch_size[0]
        mb = int(self.config.get("micro_batch_size", 0) or batch_size)
        mb = max(1, min(mb, batch_size))
        batch_prompts = [prompts[start : min(start + mb, batch_size)] for start in range(0, batch_size, mb)]
        if isinstance(self.module, FSDP):
            if not self._bf16_synced or self._bf16_model is None:
                self._sync_bf16_weights()
            gen_module = self._bf16_model
        else:
            self.module.eval()
            gen_module = self.module
        output = [self._generate_minibatch(p, gen_module=gen_module) for p in batch_prompts]
        output = DataProto.concat(output)
        return output

    @torch.no_grad()
    def _generate_minibatch(self, prompts: DataProto, gen_module: nn.Module = None) -> DataProto:
        if gen_module is None:
            gen_module = self.module
        # make sampling args can be overriden by inputs
        do_sample = prompts.meta_info.get("do_sample", self.config.do_sample)
        is_validate = prompts.meta_info.get("validate", False)

        temperature = prompts.meta_info.get("temperature", self.config.temperature)
        response_length = prompts.meta_info.get("response_length", self.config.response_length)
        top_p = prompts.meta_info.get("top_p", self.config.get("top_p", 1.0))
        top_k = max(0, prompts.meta_info.get("top_k", self.config.get("top_k", 0)))  # to be compatible with vllm

        if not do_sample:
            # do_sample==False -> greedy decoding
            kwargs = {
                "do_sample": False,
                "num_beams": 1,
            }
        elif is_validate:
            # do validate and do sample -> use val_kwargs
            kwargs = {
                "do_sample": True,
                "num_beams": 1,
                "top_k": max(0, self.config.val_kwargs.top_k),  # to be compatible with vllm
                "top_p": self.config.val_kwargs.top_p,
                "temperature": self.config.val_kwargs.temperature,
                "num_return_sequences": 1,  # if validate, already repeat in ray_trainer
            }
        else:
            # do_sample -> use rollout config
            kwargs = {
                "do_sample": True,
                "num_beams": 1,
                "top_p": top_p,
                "top_k": top_k,
                "temperature": temperature,
                "num_return_sequences": self.config.n,
            }

        # make config according to generate mode
        generation_config = GenerationConfig(**kwargs)

        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        prompt_length = idx.size(1)
        attention_mask = prompts.batch["attention_mask"]  # left-padded attention_mask
        position_ids = prompts.batch["position_ids"]

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]
        pad_token_id = prompts.meta_info["pad_token_id"]

        gen_module.eval()
        autocast_ctx = (
            contextlib.nullcontext()
            if gen_module is self._bf16_model
            else torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16, cache_enabled=False)
        )
        with autocast_ctx:
            output = gen_module.generate(
                input_ids=idx,
                attention_mask=attention_mask,
                position_ids=position_ids,
                do_sample=do_sample,
                max_new_tokens=response_length,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                generation_config=generation_config,
                output_scores=False,  # this is potentially very large
                return_dict_in_generate=True,
                use_cache=True,
            )

        # TODO: filter out the seq with no answers like ds-chat
        seq = output.sequences
        generated_batch_size = seq.size(0)  # bs * num_return_sequences

        # huggingface generate will stop generating when all the batch reaches [EOS].
        # We have to pad to response_length
        sequence_length = prompt_length + self.config.response_length
        delta_length = sequence_length - seq.shape[1]

        if delta_length > 0:
            delta_tokens = torch.ones(size=(generated_batch_size, delta_length), device=seq.device, dtype=seq.dtype)
            delta_tokens = pad_token_id * delta_tokens
            seq = torch.cat((seq, delta_tokens), dim=1)
        assert seq.shape[1] == sequence_length

        # make necessary reputations if num_return_sequences > 1
        num_return_sequences = kwargs.get("num_return_sequences", 1)
        if num_return_sequences > 1:
            position_ids = position_ids.repeat_interleave(num_return_sequences, dim=0)
            attention_mask = attention_mask.repeat_interleave(num_return_sequences, dim=0)

        prompt = seq[:, :prompt_length]  # (generated_batch_size, prompt_length)
        response = seq[:, prompt_length:]  # (generated_batch_size, response_length)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(generated_batch_size, 1)

        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

        batch = TensorDict(
            {
                "prompts": prompt,
                "responses": response,
                "input_ids": seq,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=generated_batch_size,
        )

        # empty cache before compute old_log_prob
        get_torch_device().empty_cache()

        return DataProto(batch=batch)
