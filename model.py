"""Offline vLLM or HuggingFace (NPU/CUDA) batched inference for ALFWorld ReAct / GRPO evaluation."""
import json
import os

from alfworld_env import project_path


def sampling_options(config: dict) -> dict:
    """Translate evaluator decoding settings to vLLM SamplingParams kwargs."""
    temperature = config["temperature"]
    max_tokens = config["max_tokens"]
    top_k = config.get("top_k", 0)
    top_p = config.get("top_p", 1.0)
    penalty = config.get("repetition_penalty", 1.0)
    if temperature < 0 or max_tokens <= 0:
        raise ValueError("temperature must be nonnegative and max_tokens must be positive")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < -1:
        raise ValueError("top_k must be -1, 0 (disabled), or a positive integer")
    if not 0 < top_p <= 1 or penalty <= 0:
        raise ValueError("top_p must be in (0, 1] and repetition_penalty must be positive")
    opts = dict(
        n=1,
        temperature=temperature,
        max_tokens=max_tokens,
        top_k=-1 if top_k <= 0 else top_k,
        top_p=top_p,
        repetition_penalty=penalty,
        detokenize=False,
    )
    if config.get("seed") is not None:
        opts["seed"] = int(config["seed"])
    return opts


class ModelCaller:
    """Load one local policy via offline vLLM (CUDA) or HuggingFace transformers (NPU/CUDA fallback)."""

    def __init__(self, config: dict):
        self.config = config
        model_path = project_path(config["model"])
        if not model_path.is_dir():
            raise FileNotFoundError(f"Local model directory not found: {model_path}")
        options = sampling_options(config)
        device = str(config.get("device", "auto"))
        if device not in ("auto", "cuda", "cuda:0", "npu", "npu:0"):
            raise ValueError("device must be one of auto/cuda/cuda:0/npu/npu:0; select accelerators with *_VISIBLE_DEVICES")
        settings = config.get("vllm", {})
        allowed = {
            "tensor_parallel_size",
            "gpu_memory_utilization",
            "dtype",
            "max_model_len",
            "max_num_seqs",
            "enforce_eager",
            "enable_prefix_caching",
            "enable_chunked_prefill",
        }
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unknown vllm settings: {sorted(unknown)}")
        self.prompt_limit = config.get("max_prompt_tokens", 2048)
        if not isinstance(self.prompt_limit, int) or self.prompt_limit < 1:
            raise ValueError("max_prompt_tokens must be a positive integer")
        self.context_limit = settings.get("max_model_len", self.prompt_limit + config["max_tokens"])
        if self.context_limit < self.prompt_limit + config["max_tokens"]:
            raise ValueError("vllm.max_model_len must cover max_prompt_tokens + max_tokens")

        import torch

        self.torch = torch
        backend_req = str(os.environ.get("EVAL_BACKEND", config.get("inference_backend", "auto"))).strip().lower()
        has_cuda = torch.cuda.is_available()
        has_npu = False
        if not has_cuda:
            try:
                import torch_npu  # noqa: F401
                has_npu = torch.npu.is_available()
            except ImportError:
                has_npu = False

        use_hf = backend_req == "hf" or device.startswith("npu") or has_npu
        if not use_hf and backend_req == "auto":
            try:
                import vllm  # noqa: F401
            except ImportError:
                use_hf = True

        self.usage = dict(input_tokens=0, output_tokens=0, total_tokens=0)
        self.options = options

        if use_hf:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.backend = "hf"
            self.device_type = "npu" if has_npu else ("cuda" if has_cuda else "cpu")
            self.device = torch.device(f"{self.device_type}:0" if self.device_type in ("npu", "cuda") else "cpu")
            self.hf_batch_size = int(os.environ.get("EVAL_HF_BATCH_SIZE", str(settings.get("max_num_seqs", 16))))
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                torch_dtype=torch.bfloat16 if self.device_type != "cpu" else torch.float32,
                attn_implementation="sdpa",
                local_files_only=True,
            ).to(self.device)
            self.hf_model.eval()
            eos = self.tokenizer.eos_token_id
            generation_file = model_path / "generation_config.json"
            if generation_file.is_file():
                cfg_eos = json.loads(generation_file.read_text(encoding="utf-8")).get("eos_token_id")
                if cfg_eos is not None:
                    eos = cfg_eos
            self.hf_eos = eos
            seed = config.get("seed")
            if seed is not None:
                torch.manual_seed(int(seed))
                if self.device_type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))
                elif self.device_type == "npu":
                    torch.npu.manual_seed_all(int(seed))
            return

        self.backend = "vllm"
        tp = settings.get("tensor_parallel_size", 1)
        if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
            raise ValueError("vllm.tensor_parallel_size must be a positive integer")
        utilization = settings.get("gpu_memory_utilization", 0.6)
        if not 0 < utilization <= 1:
            raise ValueError("vllm.gpu_memory_utilization must be in (0, 1]")
        if not has_cuda:
            raise RuntimeError("The vLLM backend requires a CUDA GPU")
        if tp > torch.cuda.device_count():
            raise ValueError("tensor_parallel_size exceeds the number of visible CUDA GPUs")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams

        self.engine = LLM(
            model=str(model_path),
            tokenizer=str(model_path),
            trust_remote_code=False,
            generation_config="vllm",
            seed=int(config.get("seed", 0)),
            tensor_parallel_size=tp,
            gpu_memory_utilization=utilization,
            dtype=settings.get("dtype", "auto"),
            max_model_len=self.context_limit,
            max_num_seqs=settings.get("max_num_seqs", 32),
            enforce_eager=settings.get("enforce_eager", False),
            enable_prefix_caching=settings.get("enable_prefix_caching", True),
            enable_chunked_prefill=settings.get("enable_chunked_prefill", False),
        )
        self.tokenizer = self.engine.get_tokenizer()
        generation_file = model_path / "generation_config.json"
        if generation_file.is_file():
            eos = json.loads(generation_file.read_text(encoding="utf-8")).get("eos_token_id")
            if eos is not None:
                options["stop_token_ids"] = eos if isinstance(eos, list) else [eos]
        self.sampling_params = SamplingParams(**options)

    def __call__(self, messages):
        return self.generate_batch([messages])[0][0]

    def generate_batch(self, conversations):
        if not conversations:
            return []
        prompts_ids = []
        prompts_txt = []
        for messages in conversations:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > self.prompt_limit:
                raise ValueError(f"Prompt ({len(ids)} tokens) exceeds max_prompt_tokens ({self.prompt_limit})")
            if len(ids) + self.config["max_tokens"] > self.context_limit:
                raise ValueError("Prompt plus output budget exceeds context limit")
            prompts_ids.append(ids)
            prompts_txt.append(prompt)

        if self.backend == "hf":
            torch = self.torch
            do_sample = float(self.options["temperature"]) > 0.0
            gen_kwargs = {
                "max_new_tokens": int(self.options["max_tokens"]),
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.hf_eos,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(self.options["temperature"])
                gen_kwargs["top_p"] = float(self.options["top_p"])
                tk = int(self.options["top_k"])
                gen_kwargs["top_k"] = 0 if tk <= 0 else tk
            if float(self.options["repetition_penalty"]) != 1.0:
                gen_kwargs["repetition_penalty"] = float(self.options["repetition_penalty"])

            results = []
            with torch.no_grad():
                for start in range(0, len(prompts_txt), self.hf_batch_size):
                    chunk_txt = prompts_txt[start : start + self.hf_batch_size]
                    chunk_ids = prompts_ids[start : start + self.hf_batch_size]
                    enc = self.tokenizer(
                        chunk_txt,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    ).to(self.device)
                    in_len = int(enc["input_ids"].shape[1])
                    if self.device_type in ("npu", "cuda"):
                        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                            out_ids = self.hf_model.generate(**enc, **gen_kwargs)
                    else:
                        out_ids = self.hf_model.generate(**enc, **gen_kwargs)
                    gen_only = out_ids[:, in_len:].tolist()
                    pad_id = self.tokenizer.pad_token_id
                    for p_ids, comp_ids in zip(chunk_ids, gen_only):
                        # Strip trailing pad tokens for accurate token accounting
                        trimmed = [t for t in comp_ids if t != pad_id]
                        usage = dict(
                            input_tokens=len(p_ids),
                            output_tokens=len(trimmed),
                            total_tokens=len(p_ids) + len(trimmed),
                        )
                        for key in self.usage:
                            self.usage[key] += usage[key]
                        results.append((self.tokenizer.decode(trimmed, skip_special_tokens=True), usage))
            return results

        requests = [{"prompt_token_ids": ids} for ids in prompts_ids]
        outputs = self.engine.generate(requests, self.sampling_params, use_tqdm=False)
        if len(outputs) != len(requests):
            raise RuntimeError("vLLM returned a different number of batch responses")
        results = []
        for request, output in zip(requests, outputs):
            if output.prompt_token_ids != request["prompt_token_ids"] or len(output.outputs) != 1:
                raise RuntimeError("Unexpected vLLM response ordering or number of completions")
            completion_ids = list(output.outputs[0].token_ids)
            prompt_tokens = len(request["prompt_token_ids"])
            usage = dict(
                input_tokens=prompt_tokens,
                output_tokens=len(completion_ids),
                total_tokens=prompt_tokens + len(completion_ids),
            )
            for key in self.usage:
                self.usage[key] += usage[key]
            results.append((self.tokenizer.decode(completion_ids, skip_special_tokens=True), usage))
        return results

    def token_usage(self):
        return self.usage.copy()
