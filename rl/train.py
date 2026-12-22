"""Train the ALFWorld ReAct policy with GRPO using the bundled minimal veRL trainer."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, mkdtemp

import yaml

from agent import get_history_length, validate_agent_config
from alfworld_env import project_path
from rl import run_root
from rl.hiper.agent_system.memory.working_memory import parse_memory_config


def write_slots(path, count, split):
    """The ALFWorld environment supplies the task at reset; parquet rows are batch slots."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        dict(data_source="text", prompt=[dict(role="user", content="")],
             ability="agent", extra_info=dict(split=split, index=i))
        for i in range(count)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def _verify_sft_checkpoint_memory_compat(model_path: Path, mem_cfg) -> None:
    """Guard against silent memory_mode / memory_schema drift when starting RL from an SFT checkpoint."""
    candidates = [
        model_path.parent.parent / "latest.json",
        model_path.parent.parent.parent / "latest.json",
    ]
    for manifest_path in candidates:
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        sft_mode = manifest.get("memory_mode")
        sft_schema = manifest.get("memory_schema")
        if sft_mode and str(sft_mode).lower() != str(mem_cfg.mode).lower():
            raise ValueError(
                f"SFT checkpoint {model_path} was trained with memory_mode={sft_mode!r} "
                f"(per {manifest_path}), but RL --config resolved memory_mode={mem_cfg.mode!r}."
            )
        if (
            sft_mode == "self_memory"
            and sft_schema
            and str(sft_schema).lower() != str(mem_cfg.schema).lower()
        ):
            raise ValueError(
                f"SFT checkpoint {model_path} was trained with memory_schema={sft_schema!r} "
                f"(per {manifest_path}), but RL --config resolved memory_schema={mem_cfg.schema!r}."
            )
        return


def training_settings(base, recipe, smoke=False, experiment_name=None):
    validate_agent_config(base)
    bench = str(base.get("benchmark", "") or "")
    if bench not in ("ALFWorld", "WebShop"):
        raise ValueError(f"GRPO training supports ALFWorld or WebShop; got {bench!r}")
    mem_cfg = parse_memory_config(base)
    resolved_model = project_path(base["model"]).resolve()
    _verify_sft_checkpoint_memory_compat(resolved_model, mem_cfg)
    run_seed = int(base.get("seed", 0))
    settings = dict(recipe["overrides"])
    settings.update({
        "actor_rollout_ref.model.path": str(resolved_model),
        "data.max_prompt_length": base["max_prompt_tokens"],
        "data.max_response_length": base["max_tokens"],
        "env.max_steps": base["max_steps"],
        "env.history_length": get_history_length(base),
        "env.memory_mode": mem_cfg.mode,
        "env.memory_schema": mem_cfg.schema,
        "env.memory_enable_frontier": mem_cfg.enable_frontier,
        "env.memory_enable_state_tracking": mem_cfg.enable_state_tracking,
        "env.memory_enable_failure_inhibition": mem_cfg.enable_failure_inhibition,
        "env.memory_enable_stage_routing": mem_cfg.enable_stage_routing,
        "env.memory_enable_c2f_recall": mem_cfg.enable_c2f_recall,
        "env.seed": run_seed,
        "data.seed": run_seed,
        "trainer.seed": run_seed,
        "actor_rollout_ref.rollout.seed": run_seed,
    })
    if experiment_name is not None and str(experiment_name).strip():
        settings["trainer.experiment_name"] = str(experiment_name).strip()
    elif "trainer.experiment_name" in settings and run_seed != 0:
        exp_name = str(settings["trainer.experiment_name"])
        rewritten = re.sub(r"_s0(?=_|$)", f"_s{run_seed}", exp_name)
        if rewritten == exp_name and not re.search(rf"_s{run_seed}(?=_|$)", exp_name):
            rewritten = f"{exp_name}_s{run_seed}"
        settings["trainer.experiment_name"] = rewritten
    if smoke:
        smoke_gpus = int(os.environ.get("SMOKE_N_GPUS", "1"))
        smoke_bs = max(1, smoke_gpus)
        settings.update({
            "trainer.n_gpus_per_node": smoke_gpus,
            "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
            "actor_rollout_ref.rollout.name": "hf",
            "actor_rollout_ref.model.attn_implementation": "sdpa",
            "actor_rollout_ref.model.use_remove_padding": False,
            "actor_rollout_ref.actor.use_dynamic_bsz": False,
            "actor_rollout_ref.rollout.micro_batch_size": 2,
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
            "data.train_batch_size": smoke_bs,
            "data.val_batch_size": smoke_bs,
            "env.rollout.n": 4,
            "env.max_steps": 3,
            "data.max_response_length": 96,
            "actor_rollout_ref.actor.ppo_mini_batch_size": max(4, smoke_bs),
            "data.dataloader_num_workers": 0,
            "ray_init.num_cpus": max(4, smoke_gpus * 4),
            "trainer.total_training_steps": 1,
            "trainer.val_before_train": False,
            "trainer.test_freq": -1,
            "trainer.save_freq": 1,
            "trainer.logger": ["console"],
            "trainer.log_val_generations": 0,
        })
    if settings["algorithm.adv_estimator"] != "grpo" or settings["env.rollout.n"] < 2:
        raise ValueError("GRPO requires grouped environment rollouts (env.rollout.n >= 2)")
    env_name = str(settings.get("env.env_name", "") or "")
    if bench == "ALFWorld" and env_name != "alfworld/AlfredTWEnv":
        raise ValueError("ALFWorld benchmark requires env.env_name == 'alfworld/AlfredTWEnv'")
    if bench == "WebShop" and "webshop" not in env_name.lower():
        raise ValueError("WebShop benchmark requires env.env_name containing 'webshop'")
    return settings


def train(base, recipe, smoke, dry_run, run_dir_file=None, experiment_name=None):
    settings = training_settings(base, recipe, smoke, experiment_name=experiment_name)
    source_dir = Path(__file__).resolve().parent / "hiper"
    trainer_dir = source_dir / "verl/trainer"
    bench = str(base.get("benchmark", "ALFWorld"))
    data = project_path(base["data_dir"]).resolve()
    if dry_run:
        key_name = "WEBSHOP_DATA" if bench == "WebShop" else "ALFWORLD_DATA"
        print(yaml.safe_dump(dict(source_dir=str(source_dir), rl_output_dir=str(run_root(base)),
                                  **{key_name: str(data)}, overrides=settings), sort_keys=False))
        return
    if bench == "WebShop":
        ws_pkg = source_dir / "agent_system/environments/env_package/webshop/webshop"
        req_paths = (
            ws_pkg / "data/items_shuffle_1000.json",
            ws_pkg / "search_engine/indexes/segments_1",
            project_path("data/webshop/canonical_split_1k_seed0.json").resolve(),
            Path(settings["actor_rollout_ref.model.path"]) / "config.json",
        )
    else:
        req_paths = (
            data / "json_2.1.1/train",
            data / "json_2.1.1/valid_seen",
            Path(settings["actor_rollout_ref.model.path"]) / "config.json",
        )
    for path in req_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    sys.path.insert(0, str(source_dir))
    # Ray workers start fresh Python processes and also need the bundled minimal veRL tree.
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source_dir), os.getenv("PYTHONPATH"))))
    if bench == "ALFWorld":
        os.environ["ALFWORLD_DATA"] = str(data)
    if settings["actor_rollout_ref.rollout.name"] == "vllm":
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo

    import torch
    from verl.utils.device import get_device_name, get_torch_device, is_npu_available

    if is_npu_available and settings.get("trainer.device", "cuda") == "cuda":
        settings["trainer.device"] = "npu"
    dev_name = get_device_name()
    if dev_name in ("cuda", "npu"):
        avail_devices = get_torch_device().device_count()
    else:
        avail_devices = 0
    gpus = settings["trainer.n_gpus_per_node"]
    if avail_devices < gpus:
        raise RuntimeError(f"Recipe needs {gpus} visible {dev_name.upper()} devices; found {avail_devices}")
    root = run_root(base)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    if run_dir_file:
        rdf = Path(run_dir_file)
        rdf.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=rdf.parent, delete=False, encoding="utf-8") as fp:
            fp.write(f"{run.resolve()}\n")
        Path(fp.name).replace(rdf)
    for role, split in (("train", "train"), ("val", "test")):
        path = run / f"{split}.parquet"
        write_slots(path, settings[f"data.{role}_batch_size"], split)
        settings[f"data.{role}_files"] = str(path)
    settings["trainer.default_local_dir"] = str(run)
    config = OmegaConf.load(trainer_dir / "config/ppo_trainer.yaml")
    OmegaConf.set_struct(config, True)
    optional = {
        "actor_rollout_ref.model.attn_implementation",
        "actor_rollout_ref.rollout.micro_batch_size",
        "data.dataloader_num_workers",
    }
    for key, value in settings.items():
        OmegaConf.update(config, key, value, merge=False, force_add=key in optional)
    OmegaConf.save(config, run / "config.yaml", resolve=True)
    print(f"GRPO training run: {run}", flush=True)
    run_ppo(config)

    step = int((run / "latest_checkpointed_iteration.txt").read_text())
    export = run / f"global_step_{step}/actor/huggingface"
    if not (export / "config.json").is_file() or not any(export.glob("*.safetensors")):
        raise RuntimeError(f"Incomplete Hugging Face export: {export}")
    manifest = dict(
        base_model=settings["actor_rollout_ref.model.path"],
        checkpoint=str(export.relative_to(root)),
        step=step,
        seed=int(settings.get("env.seed", 0)),
        memory_mode=settings.get("env.memory_mode", "recent"),
        memory_schema=settings.get("env.memory_schema", "v2"),
    )
    target = root / ("smoke.json" if smoke else "latest.json")
    with NamedTemporaryFile("w", dir=root, delete=False) as fp:
        json.dump(manifest, fp)
    Path(fp.name).replace(target)
    print(f"Evaluation checkpoint: {export}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/alfworld.yaml")
    parser.add_argument("--recipe", default="configs/grpo.yaml")
    parser.add_argument("--smoke", action="store_true", help="One update on one GPU with four rollouts")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved overrides without training")
    parser.add_argument("--model", help="Override the base model for this training run")
    parser.add_argument("--data-dir", default=None, help="Override benchmark data_dir (e.g. external ALFWorld data path)")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed across env, data, trainer, and rollout")
    parser.add_argument("--rl-output-dir", default=None, help="Override base rl_output_dir for multi-seed run isolation")
    parser.add_argument("--run-dir-file", default=None, help="Write the exact resolved RUN_DIR created by this training invocation")
    parser.add_argument("--experiment-name", default=None, help="Override trainer.experiment_name explicitly")
    args = parser.parse_args()
    base = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    recipe = yaml.safe_load(project_path(args.recipe).read_text(encoding="utf-8"))
    if args.model:
        base["model"] = args.model
    if args.data_dir:
        base["data_dir"] = args.data_dir
    if args.seed is not None:
        base["seed"] = int(args.seed)
    if args.rl_output_dir:
        base["rl_output_dir"] = args.rl_output_dir
    train(base, recipe, args.smoke, args.dry_run, run_dir_file=args.run_dir_file, experiment_name=args.experiment_name)


if __name__ == "__main__":
    main()
