# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.memory_credit import (
    build_counterfactual_memory_batch,
    compute_counterfactual_memory_gains,
    compute_memory_credit_gates,
)
from verl.trainer.ppo.cmbc import run_cmbc_step
from verl.trainer.ppo.fact_credit import apply_fact_memory_credit
from verl.trainer.ppo.progress_credit import (
    apply_progress_credit,
    apply_token_shuffled_credit,
    apply_unsegmented_broadcast_credit,
)
from verl.trainer.ppo.mem_branch import (
    apply_main_freeride_suppression,
    apply_slca_memory_scaling,
    apply_verbatim_memory_exclusion,
    build_autoencoder_eval_batch,
    build_aux_batch_and_gates,
    build_branch_gen_batch,
    collect_branch_candidates,
    compute_autoencoder_scores_from_logprobs,
    compute_main_signal_breakdown,
    compute_scheduled_lambda_mem,
    interleave_main_and_aux_for_actor,
    select_branch_step_indices,
)
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.reward import compute_reward
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import reduce_metrics
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch

WorkerType = Type[Worker]


class Role(Enum):
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    RefPolicy = 4
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    GRPO = "grpo"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch["token_level_scores"]
    for i in range(len(data)):
        data_item = data[i]
        prompt_ids = data_item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
        action_valids = data_item.non_tensor_batch["is_action_valid"].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids

    valid_action_ratio = np.mean(data.non_tensor_batch["is_action_valid"].astype(np.float32)).item()
    return data, {"episode/valid_action_ratio": valid_action_ratio}


def apply_no_effect_penalty(data: DataProto, no_effect_penalty_coef: float):
    """Apply a domain-agnostic step-level penalty to no-effect or immediate-repeat steps."""
    if no_effect_penalty_coef <= 0.0 or "is_no_effect" not in data.non_tensor_batch:
        return data, {}
    reward_tensor = data.batch["token_level_scores"]
    no_effect_arr = data.non_tensor_batch["is_no_effect"].astype(np.float32)
    for i in range(len(data)):
        if no_effect_arr[i] <= 0.0:
            continue
        data_item = data[i]
        prompt_length = data_item.batch["prompts"].shape[-1]
        valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
        reward_tensor[i, valid_response_length - 1] -= no_effect_penalty_coef * float(no_effect_arr[i])
    return data, {"episode/no_effect_ratio": float(np.mean(no_effect_arr))}


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator,
    norm_adv_by_std_in_grpo=True,
    multi_turn=False,
    step_anchor_adv_coef=0.0,
    step_anchor_mode="obs",
    step_anchor_sim_threshold=0.55,
    step_return_gamma=0.0,
    step_anchor_norm_by_std=True,
    step_anchor_min_unique_trajs=2,
    step_anchor_hgpo_max_k=3,
    step_anchor_hgpo_alpha=3.0,
    efficiency_bonus_coef=0.0,
    efficiency_bonus_temp=0.1,
    mem_token_mask=None,
    act_token_mask=None,
    mem_gates=None,
    metrics_out=None,
):
    """Compute GRPO group-relative advantages for policy optimization."""
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    if adv_estimator != AdvantageEstimator.GRPO:
        raise NotImplementedError(f"Only GRPO advantage estimator is supported, got {adv_estimator!r}")

    grpo_calculation_mask = data.batch["response_mask"]
    if multi_turn:
        response_length = grpo_calculation_mask.size(1)
        grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]
    advantages, returns = core_algos.compute_grpo_outcome_advantage(
        token_level_rewards=data.batch["token_level_rewards"],
        response_mask=grpo_calculation_mask,
        index=data.non_tensor_batch["uid"],
        traj_index=data.non_tensor_batch["traj_uid"],
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        anchor_obs=data.non_tensor_batch.get("anchor_obs", None),
        step_anchor_adv_coef=step_anchor_adv_coef,
        step_anchor_mode=step_anchor_mode,
        step_anchor_sim_threshold=step_anchor_sim_threshold,
        step_return_gamma=step_return_gamma,
        step_anchor_norm_by_std=step_anchor_norm_by_std,
        step_anchor_min_unique_trajs=step_anchor_min_unique_trajs,
        step_anchor_hgpo_max_k=step_anchor_hgpo_max_k,
        step_anchor_hgpo_alpha=step_anchor_hgpo_alpha,
        efficiency_bonus_coef=efficiency_bonus_coef,
        efficiency_bonus_temp=efficiency_bonus_temp,
        is_adjust_copy=data.non_tensor_batch.get("is_adjust_copy", None),
        adjust_src_id=data.non_tensor_batch.get("adjust_src_id", None),
        prev_memory=data.non_tensor_batch.get("prev_memory", None),
        turn_idx=data.non_tensor_batch.get("turn_idx", None),
        episode_rewards=data.non_tensor_batch.get("episode_rewards", None),
        episode_lengths=data.non_tensor_batch.get("episode_lengths", None),
        mem_token_mask=mem_token_mask,
        act_token_mask=act_token_mask,
        mem_gates=mem_gates,
        metrics_out=metrics_out,
    )
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = False
        self.use_critic = False
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator != AdvantageEstimator.GRPO:
            raise NotImplementedError(f"Only GRPO is supported, got {self.config.algorithm.adv_estimator!r}")

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        # Actor
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")
    
    def _dump_episodes(self, batch, dump_path, max_episodes=10):
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}_episodes.jsonl")

        traj_uid = batch.non_tensor_batch["traj_uid"]
        turn_idx = batch.non_tensor_batch["turn_idx"]
        rewards = batch.non_tensor_batch.get("rewards", None)
        dones = batch.non_tensor_batch.get("dones", None)

        prompts = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
        outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)

        # group by traj_uid
        by_traj = {}
        for i, tid in enumerate(traj_uid):
            by_traj.setdefault(tid, []).append(i)

        # write a few full episodes
        with open(filename, "w") as f:
            for tid in list(by_traj.keys())[:max_episodes]:
                idxs = sorted(by_traj[tid], key=lambda i: turn_idx[i])
                turns = []
                for i in idxs:
                    turns.append({
                        "turn_idx": int(turn_idx[i]),
                        "prompt": prompts[i],
                        "response": outputs[i],
                        "reward": float(rewards[i]) if rewards is not None else None,
                        "done": bool(dones[i]) if dones is not None else None,
                    })
                f.write(json.dumps({"traj_uid": str(tid), "step": self.global_steps, "turns": turns}, ensure_ascii=False) + "\n")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    )
            print('validation generation end')
            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k or k.startswith('webshop_'):
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all {k} are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'val/{k}'] = v

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()
        self.async_rollout_mode = False

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _save_best_checkpoint(self):
        # path: given_path + `/best` + `/actor`
        local_best_folder = os.path.join(self.config.trainer.default_local_dir, "best")
        print(f"local_best_folder: {local_best_folder}")
        actor_local_path = os.path.join(local_best_folder, "actor")
        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, "best", "actor")
        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=None)

        # save dataloader
        dataloader_local_path = os.path.join(local_best_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        best_success_rate = -float("inf")

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output
                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    mem_token_mask = None
                    act_token_mask = None
                    mem_gates = None
                    cf_cfg = self.config.algorithm.get("cf_memory_credit", {})
                    if cf_cfg and cf_cfg.get("enable", False):
                        with _timer("cf_memory", timing_raw):
                            cf_placeholder = str(cf_cfg.get("mem_placeholder", "<memory>\nnone\n</memory>"))
                            cf_batch, cf_info = build_counterfactual_memory_batch(
                                batch,
                                self.tokenizer,
                                mem_placeholder=cf_placeholder,
                            )
                            cf_out = self.actor_rollout_wg.compute_log_prob(cf_batch)
                            cf_log_probs = cf_out.batch["old_log_probs"]
                            delta_mem, u_mem = compute_counterfactual_memory_gains(
                                old_log_probs=batch.batch["old_log_probs"],
                                cf_log_probs=cf_log_probs,
                                split_indices=cf_info["split_indices"],
                                valid_lengths=cf_info["valid_lengths"],
                                cf_valid=cf_info["cf_valid"],
                                cf_prefix_len=cf_info["cf_prefix_len"],
                                traj_uid=batch.non_tensor_batch["traj_uid"],
                                turn_idx=batch.non_tensor_batch["turn_idx"],
                                gamma_cf=float(cf_cfg.get("gamma", 0.5)),
                            )
                            mem_gates = compute_memory_credit_gates(
                                u_mem=u_mem,
                                cf_valid=cf_info["cf_valid"],
                                uid=batch.non_tensor_batch["uid"],
                                coef=float(cf_cfg.get("coef", 0.5)),
                            )
                            mem_token_mask = cf_info["mem_token_mask"]
                            act_token_mask = cf_info["act_token_mask"]

                            cf_valid_tensor = torch.tensor(
                                cf_info["cf_valid"], dtype=torch.bool, device=delta_mem.device
                            )
                            cf_valid_ratio = (
                                float(cf_valid_tensor.float().mean().item())
                                if len(cf_info["cf_valid"]) > 0
                                else 0.0
                            )
                            cf_metrics = {
                                "memory/cf_valid_ratio": cf_valid_ratio,
                                "memory/gate_mean": float(mem_gates.mean().item()),
                                "memory/gate_std": (
                                    float(mem_gates.std(unbiased=False).item())
                                    if mem_gates.numel() > 1
                                    else 0.0
                                ),
                            }
                            if cf_valid_tensor.any():
                                valid_gains = delta_mem[cf_valid_tensor]
                                cf_metrics["memory/cf_gain_mean"] = float(valid_gains.mean().item())
                                cf_metrics["memory/cf_gain_std"] = (
                                    float(valid_gains.std(unbiased=False).item())
                                    if valid_gains.numel() > 1
                                    else 0.0
                                )
                            else:
                                cf_metrics["memory/cf_gain_mean"] = 0.0
                                cf_metrics["memory/cf_gain_std"] = 0.0
                            metrics.update(cf_metrics)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    with _timer("adv", timing_raw):
                        batch.batch["token_level_scores"] = reward_tensor
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        if self.config.actor_rollout_ref.actor.get("use_invalid_action_penalty", True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        no_effect_coef = float(self.config.actor_rollout_ref.actor.get("no_effect_penalty_coef", 0.0))
                        if no_effect_coef > 0.0:
                            batch, no_effect_metrics = apply_no_effect_penalty(
                                batch,
                                no_effect_penalty_coef=no_effect_coef,
                            )
                            metrics.update(no_effect_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        step_anchor_adv_coef = float(self.config.algorithm.get("step_anchor_adv_coef", 0.0))
                        step_anchor_mode = str(self.config.algorithm.get("step_anchor_mode", "obs"))
                        step_anchor_sim_threshold = float(
                            self.config.algorithm.get("step_anchor_sim_threshold", 0.55)
                        )
                        step_return_gamma = float(self.config.algorithm.get("step_return_gamma", 0.0))
                        step_anchor_norm_by_std = bool(self.config.algorithm.get("step_anchor_norm_by_std", True))
                        step_anchor_min_unique_trajs = int(self.config.algorithm.get("step_anchor_min_unique_trajs", 2))
                        step_anchor_hgpo_max_k = int(self.config.algorithm.get("step_anchor_hgpo_max_k", 3))
                        step_anchor_hgpo_alpha = float(self.config.algorithm.get("step_anchor_hgpo_alpha", 3.0))
                        efficiency_bonus_coef = float(self.config.algorithm.get("efficiency_bonus_coef", 0.0))
                        efficiency_bonus_temp = float(self.config.algorithm.get("efficiency_bonus_temp", 0.1))
                        adv_metrics = {}
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            step_anchor_adv_coef=step_anchor_adv_coef,
                            step_anchor_mode=step_anchor_mode,
                            step_anchor_sim_threshold=step_anchor_sim_threshold,
                            step_return_gamma=step_return_gamma,
                            step_anchor_norm_by_std=step_anchor_norm_by_std,
                            step_anchor_min_unique_trajs=step_anchor_min_unique_trajs,
                            step_anchor_hgpo_max_k=step_anchor_hgpo_max_k,
                            step_anchor_hgpo_alpha=step_anchor_hgpo_alpha,
                            efficiency_bonus_coef=efficiency_bonus_coef,
                            efficiency_bonus_temp=efficiency_bonus_temp,
                            mem_token_mask=mem_token_mask,
                            act_token_mask=act_token_mask,
                            mem_gates=mem_gates,
                            metrics_out=adv_metrics,
                        )
                        if adv_metrics:
                            metrics.update(adv_metrics)
                        copy_mask_np = batch.non_tensor_batch.get("is_adjust_copy", None)
                        if copy_mask_np is not None and np.any(copy_mask_np):
                            copy_mask_t = torch.as_tensor(
                                np.asarray(copy_mask_np, dtype=bool),
                                dtype=torch.bool,
                                device=batch.batch["response_mask"].device,
                            )
                            batch.batch["response_mask"][copy_mask_t] = 0
                            batch.batch["advantages"][copy_mask_t] = 0.0
                            batch.batch["returns"][copy_mask_t] = 0.0
                            if "loss_mask" in batch.batch.keys():
                                resp_len = batch.batch["responses"].size(1)
                                batch.batch["loss_mask"][copy_mask_t, -resp_len:] = 0
                        if bool(self.config.algorithm.get("exclude_verbatim_mem_adv", False)):
                            vm_metrics: dict[str, float] = {}
                            apply_verbatim_memory_exclusion(
                                batch,
                                self.tokenizer,
                                stats_out=vm_metrics,
                                mode=str(self.config.algorithm.get("verbatim_mem_zero_mode", "pos_only")),
                            )
                            metrics.update(vm_metrics)
                        fc_cfg = self.config.algorithm.get("fact_credit", {})
                        pc_cfg = self.config.algorithm.get("progress_credit", {})
                        cur_env_name = str(self.config.env.get("env_name", ""))
                        cur_mem_schema = str(self.config.env.get("memory_schema", "v3_1"))
                        routing_mode = str(
                            self.config.algorithm.get("credit_routing_mode", "segmented") or "segmented"
                        ).strip().lower()
                        raw_probe_steps = self.config.trainer.get("dump_probe_steps", None) or []
                        dump_probe_steps = {int(s) for s in raw_probe_steps}
                        should_dump_probe = int(getattr(self, "global_steps", 0)) in dump_probe_steps
                        probe_adv_grpo = None
                        probe_delta_fact = None
                        probe_delta_prog = None
                        if should_dump_probe:
                            probe_adv_grpo = batch.batch["advantages"].detach().cpu().clone()
                            probe_delta_fact = torch.zeros_like(probe_adv_grpo)
                            probe_delta_prog = torch.zeros_like(probe_adv_grpo)
                        if routing_mode == "unsegmented_broadcast":
                            probe_aux: dict[str, torch.Tensor] | None = {} if should_dump_probe else None
                            ug_metrics = apply_unsegmented_broadcast_credit(
                                batch=batch,
                                tokenizer=self.tokenizer,
                                fc_cfg=fc_cfg,
                                prog_cfg=pc_cfg,
                                memory_schema=cur_mem_schema,
                                env_name=cur_env_name,
                                aux_out=probe_aux,
                            )
                            if probe_aux is not None:
                                probe_delta_fact = probe_aux.get("delta_fact", probe_delta_fact)
                                probe_delta_prog = probe_aux.get("delta_prog", probe_delta_prog)
                            metrics.update(ug_metrics)
                        elif routing_mode == "token_shuffle":
                            shuf_seed = int(self.config.algorithm.get("credit_shuffle_seed", 20261219))
                            probe_aux = {} if should_dump_probe else None
                            ts_metrics = apply_token_shuffled_credit(
                                batch=batch,
                                tokenizer=self.tokenizer,
                                fc_cfg=fc_cfg,
                                prog_cfg=pc_cfg,
                                memory_schema=cur_mem_schema,
                                env_name=cur_env_name,
                                shuffle_seed=shuf_seed,
                                step_idx=int(getattr(self, "global_steps", 0)),
                                aux_out=probe_aux,
                            )
                            if probe_aux is not None:
                                probe_delta_fact = probe_aux.get("delta_fact", probe_delta_fact)
                                probe_delta_prog = probe_aux.get("delta_prog", probe_delta_prog)
                            metrics.update(ts_metrics)
                        elif routing_mode == "segmented":
                            adv_after_fact = probe_adv_grpo
                            if fc_cfg and bool(fc_cfg.get("enable", False)):
                                fc_metrics = apply_fact_memory_credit(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    fc_cfg=fc_cfg,
                                    memory_schema=cur_mem_schema,
                                    env_name=cur_env_name,
                                )
                                metrics.update(fc_metrics)
                                if should_dump_probe:
                                    adv_after_fact = batch.batch["advantages"].detach().cpu().clone()
                                    probe_delta_fact = adv_after_fact - probe_adv_grpo

                            if pc_cfg and bool(pc_cfg.get("enable", False)):
                                pc_metrics = apply_progress_credit(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    prog_cfg=pc_cfg,
                                    env_name=cur_env_name,
                                    memory_schema=cur_mem_schema,
                                )
                                metrics.update(pc_metrics)
                                if should_dump_probe and adv_after_fact is not None:
                                    probe_delta_prog = batch.batch["advantages"].detach().cpu() - adv_after_fact
                        else:
                            raise ValueError(f"Unsupported algorithm.credit_routing_mode={routing_mode!r}")

                    actor_batch = batch
                    mb_cfg = self.config.algorithm.get("mem_branch", {})
                    if mb_cfg and mb_cfg.get("enable", False):
                        with _timer("mem_branch", timing_raw):
                            slca_metrics: dict[str, float] = {}
                            main_mem_adv_scale = float(mb_cfg.get("main_mem_adv_scale", 1.0))
                            apply_slca_memory_scaling(
                                batch,
                                self.tokenizer,
                                mem_adv_scale=main_mem_adv_scale,
                                stats_out=slca_metrics,
                            )
                            base_lambda_mem = float(mb_cfg.get("lambda_mem", 0.5))
                            eff_lambda_mem = compute_scheduled_lambda_mem(
                                global_step=int(self.global_steps),
                                base_lambda=base_lambda_mem,
                                anneal_start_step=int(mb_cfg.get("lambda_mem_anneal_start_step", 0)),
                                anneal_end_step=int(mb_cfg.get("lambda_mem_anneal_end_step", 0)),
                                min_lambda=float(mb_cfg.get("lambda_mem_min", 0.0)),
                            )
                            suppress_scale = (
                                max(0.0, min(1.0, float(eff_lambda_mem) / base_lambda_mem))
                                if base_lambda_mem > 0.0
                                else 0.0
                            )
                            if eff_lambda_mem <= 0.0:
                                main_valid_tokens = float(batch.batch["response_mask"].sum().item())
                                ppo_mbs = int(self.config.actor_rollout_ref.actor.ppo_mini_batch_size)
                                ppo_epochs = int(self.config.actor_rollout_ref.actor.ppo_epochs)
                                main_sig = compute_main_signal_breakdown(batch, self.tokenizer)
                                metrics.update(slca_metrics)
                                metrics.update(main_sig)
                                metrics.update(
                                    {
                                        "mem_branch/effective_lambda_mem": 0.0,
                                        "mem_branch/effective_suppress_scale": 0.0,
                                        "mem_branch/n_branched": 0.0,
                                        "mem_branch/n_triggered": 0.0,
                                        "mem_branch/aux_triggered_tokens": 0.0,
                                        "mem_branch/aux_rows_in_actor": 0.0,
                                        "mem_branch/aux_pad_rows": 0.0,
                                        "mem_branch/main_freeride_suppressed": 0.0,
                                        "mem_branch/main_freeride_suppressed_tokens": 0.0,
                                        "mem_branch/main_valid_tokens": main_valid_tokens,
                                        "mem_branch/signal_aux_neg_diff_abs_adv_sum": 0.0,
                                        "mem_branch/signal_aux_neg_bg_abs_adv_sum": 0.0,
                                        "mem_branch/signal_aux_pos_abs_adv_sum": 0.0,
                                        "mem_branch/signal_aux_to_main_mem_adv_ratio": 0.0,
                                        "mem_branch/n_optimizer_steps": float(
                                            int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                        ),
                                        "mem_branch/n_optimizer_steps_main_only": float(
                                            int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                        ),
                                    }
                                )
                            else:
                                score_mode = str(mb_cfg.get("score_mode", "judge_server"))
                                world_size = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
                                if score_mode == "cmbc_rollout":
                                    def _cmbc_generate_fn(dp: DataProto) -> DataProto:
                                        dp_pad, dp_pad_sz = pad_dataproto_to_divisor(
                                            dp, self.actor_rollout_wg.world_size
                                        )
                                        out_pad = self.actor_rollout_wg.generate_sequences(dp_pad)
                                        return unpad_dataproto(out_pad, pad_size=dp_pad_sz)

                                    aux_batch, mb_metrics = run_cmbc_step(
                                        batch=batch,
                                        generate_fn=_cmbc_generate_fn,
                                        tokenizer=self.tokenizer,
                                        mb_cfg=mb_cfg,
                                        max_prompt_length=int(self.config.data.max_prompt_length),
                                        max_env_steps=int(self.config.env.max_steps),
                                        history_length=int(self.config.env.history_length),
                                        lambda_mem=eff_lambda_mem,
                                        temperature=float(self.config.actor_rollout_ref.rollout.temperature),
                                        pad_divisor=int(world_size),
                                        seed=int(self.global_steps) * 997 + int(self.config.env.get("seed", 0)),
                                        memory_schema=str(self.config.env.get("memory_schema", "v2")),
                                    )
                                    main_sig = compute_main_signal_breakdown(batch, self.tokenizer)
                                    mb_metrics.update(main_sig)
                                    aux_abs_total = (
                                        mb_metrics.get("mem_branch/signal_aux_neg_diff_abs_adv_sum", 0.0)
                                        + mb_metrics.get("mem_branch/signal_aux_neg_bg_abs_adv_sum", 0.0)
                                        + mb_metrics.get("mem_branch/signal_aux_pos_abs_adv_sum", 0.0)
                                    )
                                    mb_metrics["mem_branch/signal_aux_to_main_mem_adv_ratio"] = float(
                                        aux_abs_total
                                        / max(1e-6, main_sig.get("mem_branch/signal_main_mem_abs_adv_sum", 0.0))
                                    )
                                    batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                                    if aux_batch is not None and len(aux_batch) > 0:
                                        aux_old_lp = self.actor_rollout_wg.compute_log_prob(aux_batch)
                                        if "entropys" in aux_old_lp.batch.keys():
                                            aux_old_lp.batch.pop("entropys")
                                        aux_batch = aux_batch.union(aux_old_lp)

                                        if self.use_reference_policy:
                                            if not self.ref_in_actor:
                                                aux_ref_lp = self.ref_policy_wg.compute_ref_log_prob(aux_batch)
                                            else:
                                                aux_ref_lp = self.actor_rollout_wg.compute_ref_log_prob(aux_batch)
                                            aux_batch = aux_batch.union(aux_ref_lp)

                                        actor_batch = interleave_main_and_aux_for_actor(batch, aux_batch)
                                    else:
                                        actor_batch = batch

                                    main_valid_tokens = float(batch.batch["response_mask"].sum().item())
                                    ppo_mbs = int(self.config.actor_rollout_ref.actor.ppo_mini_batch_size)
                                    ppo_epochs = int(self.config.actor_rollout_ref.actor.ppo_epochs)
                                    mb_metrics.update(slca_metrics)
                                    mb_metrics["mem_branch/effective_lambda_mem"] = float(eff_lambda_mem)
                                    mb_metrics["mem_branch/effective_suppress_scale"] = float(suppress_scale)
                                    mb_metrics["mem_branch/main_valid_tokens"] = main_valid_tokens
                                    mb_metrics["mem_branch/n_optimizer_steps"] = float(
                                        int(np.ceil(len(actor_batch) / max(1, ppo_mbs))) * ppo_epochs
                                    )
                                    mb_metrics["mem_branch/n_optimizer_steps_main_only"] = float(
                                        int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                    )
                                    metrics.update(mb_metrics)
                                else:
                                    judge_url = str(mb_cfg.get("judge_url", "") or os.environ.get("MEM_BRANCH_JUDGE_URL", ""))
                                    if score_mode == "judge_server" and not judge_url:
                                        raise RuntimeError("algorithm.mem_branch.enable=True with score_mode=judge_server requires judge_url or MEM_BRANCH_JUDGE_URL")
                                    size_div = np.lcm.reduce(
                                        np.array(
                                            [
                                                self.config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu * world_size,
                                                self.config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu * world_size,
                                                self.config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu * world_size,
                                            ]
                                        )
                                    ).item()
                                    sel_stats: dict[str, float] = {}
                                    sel_indices = select_branch_step_indices(
                                        batch=batch,
                                        tokenizer=self.tokenizer,
                                        max_branch_steps=int(mb_cfg.get("max_branch_steps", 128)),
                                        size_divisor=int(size_div),
                                        seed=int(self.global_steps) * 997 + int(self.config.env.get("seed", 0)),
                                        stats_out=sel_stats,
                                    )
                                    if sel_indices:
                                        num_extra = int(mb_cfg.get("num_extra_cands", 3))
                                        branch_gen = build_branch_gen_batch(
                                            batch=batch,
                                            sel_indices=sel_indices,
                                            num_extra=num_extra,
                                            tokenizer=self.tokenizer,
                                        )
                                        branch_gen_pad, branch_pad_sz = pad_dataproto_to_divisor(
                                            branch_gen, self.actor_rollout_wg.world_size
                                        )
                                        extra_out_pad = self.actor_rollout_wg.generate_sequences(branch_gen_pad)
                                        extra_out = unpad_dataproto(extra_out_pad, pad_size=branch_pad_sz)

                                        precomputed_scores = None
                                        precomputed_ms = 0.0
                                        precomputed_cands = None
                                        if score_mode == "self_autoencoder":
                                            precomputed_cands = collect_branch_candidates(
                                                batch=batch,
                                                extra_out=extra_out,
                                                sel_indices=sel_indices,
                                                num_extra=num_extra,
                                                tokenizer=self.tokenizer,
                                            )
                                            ae_dp, ae_spans, _ae_pad = build_autoencoder_eval_batch(
                                                judge_items=precomputed_cands[0],
                                                tokenizer=self.tokenizer,
                                                pad_divisor=int(size_div),
                                                decoupled_obs=bool(mb_cfg.get("ae_decoupled_obs", True)),
                                            )
                                            t_ae0 = time.perf_counter()
                                            if self.use_reference_policy and not self.ref_in_actor:
                                                ae_out = self.ref_policy_wg.compute_ref_log_prob(ae_dp)
                                                ae_lp = ae_out.batch["ref_log_prob"]
                                            else:
                                                ae_dp.meta_info["temperature"] = float(
                                                    self.config.actor_rollout_ref.rollout.temperature
                                                )
                                                ae_out = self.actor_rollout_wg.compute_log_prob(ae_dp)
                                                ae_lp = ae_out.batch["old_log_probs"]
                                            precomputed_ms = (
                                                1000.0 * (time.perf_counter() - t_ae0) / max(1, len(ae_spans))
                                            )
                                            raw_ceil = mb_cfg.get("ae_prev_ceil", -0.3)
                                            ae_prev_ceil = float(raw_ceil) if raw_ceil is not None else None
                                            precomputed_scores = compute_autoencoder_scores_from_logprobs(
                                                ref_log_prob=ae_lp,
                                                spans=ae_spans,
                                                ae_prev_ceil=ae_prev_ceil,
                                                ae_obs_weight=float(mb_cfg.get("ae_obs_weight", 1.0)),
                                            )

                                        raw_max_bot = mb_cfg.get("max_bot_score", 0.0)
                                        max_bot_score = float(raw_max_bot) if raw_max_bot is not None else None
                                        raw_bg_cap = mb_cfg.get("diff_bg_cap_ratio", 0.25)
                                        diff_bg_cap_ratio = float(raw_bg_cap) if raw_bg_cap is not None else None
                                        ident_low_thr = (
                                            float(mb_cfg.get("ae_low_score_thr", -2.0))
                                            if score_mode == "self_autoencoder"
                                            else max_bot_score
                                        )
                                        aux_batch, suppress_ids, mb_metrics = build_aux_batch_and_gates(
                                            batch=batch,
                                            extra_out=extra_out,
                                            sel_indices=sel_indices,
                                            num_extra=num_extra,
                                            tokenizer=self.tokenizer,
                                            judge_url=judge_url,
                                            margin_low_thr=float(mb_cfg.get("margin_low_thr", 3.0)),
                                            min_spread=float(mb_cfg.get("min_spread", 4.0)),
                                            lambda_mem=eff_lambda_mem,
                                            temperature=float(self.config.actor_rollout_ref.rollout.temperature),
                                            pad_divisor=int(world_size),
                                            max_bot_score=max_bot_score,
                                            diff_mask_mode=str(mb_cfg.get("diff_mask_mode", "nearest_better")),
                                            diff_min_tokens=int(mb_cfg.get("diff_min_tokens", 1)),
                                            diff_bg_weight=float(mb_cfg.get("diff_bg_weight", 0.0)),
                                            diff_bg_cap_ratio=diff_bg_cap_ratio,
                                            pos_pull_coef=float(mb_cfg.get("pos_pull_coef", 0.0)),
                                            pos_min_score=float(mb_cfg.get("pos_min_score", 2.0)),
                                            pos_max_len_ratio=float(mb_cfg.get("pos_max_len_ratio", 1.15)),
                                            precomputed_scores=precomputed_scores,
                                            precomputed_ms_per_cand=precomputed_ms,
                                            precomputed_candidates=precomputed_cands,
                                            all_identical_low_thr=ident_low_thr,
                                        )
                                        mb_metrics.update(sel_stats)
                                        if precomputed_scores:
                                            ae_arr = np.asarray(precomputed_scores, dtype=np.float64)
                                            mb_metrics["mem_branch/ae_score_mean"] = float(ae_arr.mean())
                                            mb_metrics["mem_branch/ae_score_std"] = float(ae_arr.std())
                                        if mb_cfg.get("suppress_main_freeride", True):
                                            n_sup = apply_main_freeride_suppression(
                                                batch,
                                                suppress_ids,
                                                self.tokenizer,
                                                stats_out=mb_metrics,
                                                suppress_scale=suppress_scale,
                                            )
                                            mb_metrics["mem_branch/main_freeride_suppressed"] = float(n_sup)

                                        main_sig = compute_main_signal_breakdown(batch, self.tokenizer)
                                        mb_metrics.update(main_sig)
                                        aux_abs_total = (
                                            mb_metrics.get("mem_branch/signal_aux_neg_diff_abs_adv_sum", 0.0)
                                            + mb_metrics.get("mem_branch/signal_aux_neg_bg_abs_adv_sum", 0.0)
                                            + mb_metrics.get("mem_branch/signal_aux_pos_abs_adv_sum", 0.0)
                                        )
                                        mb_metrics["mem_branch/signal_aux_to_main_mem_adv_ratio"] = float(
                                            aux_abs_total
                                            / max(1e-6, main_sig.get("mem_branch/signal_main_mem_abs_adv_sum", 0.0))
                                        )

                                        batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                                        if aux_batch is not None and len(aux_batch) > 0:
                                            aux_old_lp = self.actor_rollout_wg.compute_log_prob(aux_batch)
                                            if "entropys" in aux_old_lp.batch.keys():
                                                aux_old_lp.batch.pop("entropys")
                                            aux_batch = aux_batch.union(aux_old_lp)

                                            if self.use_reference_policy:
                                                if not self.ref_in_actor:
                                                    aux_ref_lp = self.ref_policy_wg.compute_ref_log_prob(aux_batch)
                                                else:
                                                    aux_ref_lp = self.actor_rollout_wg.compute_ref_log_prob(aux_batch)
                                                aux_batch = aux_batch.union(aux_ref_lp)

                                            actor_batch = interleave_main_and_aux_for_actor(batch, aux_batch)
                                        else:
                                            actor_batch = batch

                                        main_valid_tokens = float(batch.batch["response_mask"].sum().item())
                                        ppo_mbs = int(self.config.actor_rollout_ref.actor.ppo_mini_batch_size)
                                        ppo_epochs = int(self.config.actor_rollout_ref.actor.ppo_epochs)
                                        mb_metrics.update(slca_metrics)
                                        mb_metrics["mem_branch/effective_lambda_mem"] = float(eff_lambda_mem)
                                        mb_metrics["mem_branch/effective_suppress_scale"] = float(suppress_scale)
                                        mb_metrics["mem_branch/main_valid_tokens"] = main_valid_tokens
                                        mb_metrics["mem_branch/n_optimizer_steps"] = float(
                                            int(np.ceil(len(actor_batch) / max(1, ppo_mbs))) * ppo_epochs
                                        )
                                        mb_metrics["mem_branch/n_optimizer_steps_main_only"] = float(
                                            int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                        )
                                        metrics.update(mb_metrics)
                                    else:
                                        main_valid_tokens = float(batch.batch["response_mask"].sum().item())
                                        ppo_mbs = int(self.config.actor_rollout_ref.actor.ppo_mini_batch_size)
                                        ppo_epochs = int(self.config.actor_rollout_ref.actor.ppo_epochs)
                                        main_sig = compute_main_signal_breakdown(batch, self.tokenizer)
                                        metrics.update(slca_metrics)
                                        metrics.update(main_sig)
                                        metrics.update(sel_stats)
                                        metrics.update(
                                            {
                                                "mem_branch/effective_lambda_mem": float(eff_lambda_mem),
                                                "mem_branch/effective_suppress_scale": float(suppress_scale),
                                                "mem_branch/n_branched": 0.0,
                                                "mem_branch/n_triggered": 0.0,
                                                "mem_branch/aux_triggered_tokens": 0.0,
                                                "mem_branch/aux_rows_in_actor": 0.0,
                                                "mem_branch/aux_pad_rows": 0.0,
                                                "mem_branch/main_valid_tokens": main_valid_tokens,
                                                "mem_branch/signal_aux_neg_diff_abs_adv_sum": 0.0,
                                                "mem_branch/signal_aux_neg_bg_abs_adv_sum": 0.0,
                                                "mem_branch/signal_aux_pos_abs_adv_sum": 0.0,
                                                "mem_branch/signal_aux_to_main_mem_adv_ratio": 0.0,
                                                "mem_branch/n_optimizer_steps": float(
                                                    int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                                ),
                                                "mem_branch/n_optimizer_steps_main_only": float(
                                                    int(np.ceil(len(batch) / max(1, ppo_mbs))) * ppo_epochs
                                                ),
                                            }
                                        )

                    if should_dump_probe:
                        probe_dir = Path(self.config.trainer.default_local_dir) / "probe_batches"
                        probe_dir.mkdir(parents=True, exist_ok=True)
                        probe_path = probe_dir / f"step_{int(self.global_steps):04d}.pt"
                        probe_tmp = probe_path.with_suffix(".pt.tmp")
                        actor_b = actor_batch.batch
                        actor_nt = actor_batch.non_tensor_batch
                        actor_cfg = self.config.actor_rollout_ref.actor
                        meta_keys = (
                            "uid",
                            "traj_uid",
                            "turn_idx",
                            "is_adjust_copy",
                            "active_masks",
                            "anchor_obs",
                            "prev_memory",
                            "prompt_text",
                        )
                        non_tensor_meta = {}
                        for mk in meta_keys:
                            if mk in actor_nt:
                                mv = actor_nt[mk]
                                non_tensor_meta[mk] = mv.tolist() if hasattr(mv, "tolist") else list(mv)
                        probe_payload = {
                            "global_step": int(self.global_steps),
                            "routing_mode": str(routing_mode),
                            "env_name": str(cur_env_name),
                            "memory_schema": str(cur_mem_schema),
                            "input_ids": actor_b["input_ids"].detach().cpu().clone(),
                            "attention_mask": actor_b["attention_mask"].detach().cpu().clone(),
                            "position_ids": actor_b["position_ids"].detach().cpu().clone(),
                            "prompts": actor_b["prompts"].detach().cpu().clone(),
                            "responses": actor_b["responses"].detach().cpu().clone(),
                            "response_mask": (
                                actor_b["response_mask"].detach().cpu().clone()
                                if "response_mask" in actor_b.keys()
                                else actor_b["attention_mask"][:, -actor_b["responses"].size(1) :].detach().cpu().clone()
                            ),
                            "old_log_probs": actor_b["old_log_probs"].detach().cpu().clone(),
                            "ref_log_prob": (
                                actor_b["ref_log_prob"].detach().cpu().clone()
                                if "ref_log_prob" in actor_b.keys()
                                else None
                            ),
                            "advantages_grpo": probe_adv_grpo,
                            "advantages_final": actor_b["advantages"].detach().cpu().clone(),
                            "delta_fact": probe_delta_fact,
                            "delta_prog": probe_delta_prog,
                            "non_tensor_meta": non_tensor_meta,
                            "ppo_cfg": {
                                "clip_ratio": float(actor_cfg.get("clip_ratio", 0.2)),
                                "clip_ratio_low": actor_cfg.get("clip_ratio_low", None),
                                "clip_ratio_high": actor_cfg.get("clip_ratio_high", None),
                                "clip_ratio_c": float(actor_cfg.get("clip_ratio_c", 3.0)),
                                "loss_agg_mode": str(actor_cfg.get("loss_agg_mode", "token-mean")),
                                "use_kl_loss": bool(actor_cfg.get("use_kl_loss", False)),
                                "kl_loss_coef": float(actor_cfg.get("kl_loss_coef", 0.0)),
                                "kl_loss_type": str(actor_cfg.get("kl_loss_type", "low_var_kl")),
                                "entropy_coeff": float(actor_cfg.get("entropy_coeff", 0.0)),
                                "ppo_mini_batch_size": int(actor_cfg.get("ppo_mini_batch_size", 0)),
                                "ppo_epochs": int(actor_cfg.get("ppo_epochs", 1)),
                            },
                        }
                        torch.save(probe_payload, probe_tmp)
                        os.replace(probe_tmp, probe_path)

                    # update actor
                    with _timer("update_actor", timing_raw):
                        actor_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                        actor_output = self.actor_rollout_wg.update_actor(actor_batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir and (is_last_step or self.global_steps % 5 == 0):
                        with _timer("dump_rollout_generations", timing_raw):
                            print(batch.batch.keys())
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )
                            self._dump_episodes(batch, rollout_data_dir, max_episodes=20)

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                        if "val/success_rate" in val_metrics:
                            current_success_rate = val_metrics["val/success_rate"]
                            if current_success_rate > best_success_rate:
                                best_success_rate = current_success_rate
                                print(f"New best success rate: {best_success_rate:.4f} at step {self.global_steps}, saving best checkpoint.")
                                with _timer("save_best_checkpoint", timing_raw):
                                    self._save_best_checkpoint()

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=False))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
