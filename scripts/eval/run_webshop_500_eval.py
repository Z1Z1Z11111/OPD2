#!/usr/bin/env python3
"""Deterministic Zero-Leak WebShop Evaluation (`test=500` & `dev=200`) with vLLM + `F-RE` Diagnostics.

Evaluates checkpoints under the exact `WebshopEnvironmentManager` prompt/memory/projection contract
on the frozen `data/webshop/canonical_split_1k_seed0.json` split, reporting:
- Overall & Stratified (`Seen-ASIN / New-Options` vs `Unseen-ASIN`) Task Score (x100) and SR (`score==1.0`, %)
- Greedy (`temp=0.0`) + 3-Seed Sampling (`temp=0.4`, seeds `0, 1, 2`)
- Memory format validity (`step >= 2`), hidden `selected=` option-tracking accuracy,
  `Checked:` co-retention rate, disqualified-ASIN revisits, and zero-gain duplicate searches.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (
    ROOT,
    ROOT / "rl/hiper",
    ROOT / "rl/hiper/agent_system/environments/env_package/webshop/webshop",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from verl import DataProto  # noqa: F401
except ModuleNotFoundError:
    verl_stub = types.ModuleType("verl")
    verl_stub.__path__ = [str(ROOT / "rl/hiper/verl")]
    verl_stub.DataProto = object
    sys.modules["verl"] = verl_stub

try:
    import tensordict  # noqa: F401
except ModuleNotFoundError:
    td_stub = types.ModuleType("tensordict")
    td_stub.TensorDict = dict
    sys.modules["tensordict"] = td_stub

try:
    import omegaconf  # noqa: F401
except ModuleNotFoundError:
    oc_stub = types.ModuleType("omegaconf")
    oc_stub.OmegaConf = object
    sys.modules["omegaconf"] = oc_stub

try:
    import ray  # noqa: F401
except ModuleNotFoundError:
    ray_stub = types.ModuleType("ray")

    def _ray_remote_stub(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda cls_or_fn: cls_or_fn

    ray_stub.remote = _ray_remote_stub
    sys.modules["ray"] = ray_stub

import importlib.util

_proj_spec = importlib.util.spec_from_file_location(
    "_ws_projection",
    ROOT / "rl/hiper/agent_system/environments/env_package/webshop/projection.py",
)
_proj_mod = importlib.util.module_from_spec(_proj_spec)
assert _proj_spec is not None and _proj_spec.loader is not None
_proj_spec.loader.exec_module(_proj_mod)
webshop_projection = _proj_mod.webshop_projection

_ws_prompt_spec = importlib.util.spec_from_file_location(
    "_ws_prompts",
    ROOT / "rl/hiper/agent_system/environments/prompts/webshop.py",
)
_ws_prompt_mod = importlib.util.module_from_spec(_ws_prompt_spec)
assert _ws_prompt_spec is not None and _ws_prompt_spec.loader is not None
_ws_prompt_spec.loader.exec_module(_ws_prompt_mod)
WEBSHOP_TEMPLATE = _ws_prompt_mod.WEBSHOP_TEMPLATE
WEBSHOP_TEMPLATE_NO_HIS = _ws_prompt_mod.WEBSHOP_TEMPLATE_NO_HIS
render_webshop_self_memory_prompt = _ws_prompt_mod.render_webshop_self_memory_prompt
from agent_system.memory.self_memory import SelfMemoryEpisode
from verl.trainer.ppo.webshop_credit import (
    _extract_prev_ws_state,
    _norm_ws,
    new_webshop_public_fact_store,
    parse_webshop_public_goal,
    update_webshop_public_facts,
)

SPLIT_PATH = ROOT / "data/webshop/canonical_split_1k_seed0.json"


def _extract_webshop_task(obs: str) -> str:
    txt = str(obs or "")
    m = re.search(r"Instruction:\s*(?:\[SEP\]\s*)?(.*?)(?:\s*\[SEP\]\s*(?:Search|Back to Search)|$)", txt, re.DOTALL)
    if m is not None and m.group(1).strip():
        return m.group(1).strip()
    return txt.strip()


def _format_webshop_actions(avail: dict) -> str:
    if not isinstance(avail, dict):
        return ""
    actions: list[str] = []
    if avail.get("has_search_bar", False):
        actions.append("'search[<query>]'")
    for item in avail.get("clickables", []):
        s = str(item).strip()
        if not s or s.lower() == "search":
            continue
        actions.append(f"'click[{s}]'")
    return ", ".join(actions)


def _apply_canonical_split(env: Any, payload: dict) -> None:
    env.server.product_prices = {str(k): float(v) for k, v in payload["product_prices"].items()}
    env.server.goals = list(payload["goals"])
    env.server.weights = [float(g["weight"]) for g in env.server.goals]
    env.server.cum_weights = [0.0] + np.cumsum(env.server.weights).tolist()


def _make_sampling_params(temperature: float, max_tokens: int, seed: int | None):
    try:
        from vllm import SamplingParams
        return SamplingParams(
            temperature=float(temperature),
            top_p=1.0,
            top_k=-1,
            max_tokens=int(max_tokens),
            seed=None if seed is None else int(seed),
        )
    except ImportError:
        return types.SimpleNamespace(
            temperature=float(temperature),
            top_p=1.0,
            top_k=-1,
            max_tokens=int(max_tokens),
            seed=None if seed is None else int(seed),
        )


class _HFLLMWrapper:
    """Zero-vLLM batched HuggingFace generator matching vLLM LLM.generate(prompts, sp) for NPU/CUDA."""

    def __init__(self, model_path: str, tokenizer: Any, batch_size: int = 32):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.tokenizer = tokenizer
        self.batch_size = max(1, int(batch_size))
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.device_type = "cpu"
        if torch.cuda.is_available():
            self.device_type = "cuda"
        else:
            try:
                import torch_npu  # noqa: F401
                if torch.npu.is_available():
                    self.device_type = "npu"
            except ImportError:
                pass
        self.device = torch.device(f"{self.device_type}:0" if self.device_type in ("cuda", "npu") else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if self.device_type != "cpu" else torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def generate(self, prompts: list[str], sp: Any, use_tqdm: bool = False):
        torch = self.torch
        do_sample = float(getattr(sp, "temperature", 0.0)) > 0.0
        max_new = int(getattr(sp, "max_tokens", 640))
        seed = getattr(sp, "seed", None)
        if seed is not None:
            torch.manual_seed(int(seed))
            if self.device_type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            elif self.device_type == "npu":
                torch.npu.manual_seed_all(int(seed))

        results = []
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(sp.temperature)
            gen_kwargs["top_p"] = float(getattr(sp, "top_p", 1.0))
            gen_kwargs["top_k"] = 0

        with torch.no_grad():
            for start in range(0, len(prompts), self.batch_size):
                chunk = prompts[start : start + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self.device)
                in_len = int(enc["input_ids"].shape[1])
                if self.device_type in ("cuda", "npu"):
                    with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                        out_ids = self.model.generate(**enc, **gen_kwargs)
                else:
                    out_ids = self.model.generate(**enc, **gen_kwargs)
                gen_only = out_ids[:, in_len:]
                texts = self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)
                for txt in texts:
                    results.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=txt)]))
        return results


def evaluate_single_spec(
    llm,
    tokenizer,
    env: Any,
    goal_indices: list[int],
    train_asins: set[str],
    temperature: float,
    seed: int | None,
    max_steps: int = 15,
    history_length: int = 2,
    memory_mode: str = "self_memory",
    memory_schema: str = "webshop_v3_1",
    max_prompt_tokens: int = 4096,
    max_tokens: int = 640,
    clear_selected_in_prev_mem: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from web_agent_site.envs import WebAgentTextEnv

    sp = _make_sampling_params(temperature=temperature, max_tokens=max_tokens, seed=seed)

    n_eps = len(goal_indices)
    is_self_mem = str(memory_mode).lower() == "self_memory"
    sess_tag = "rand" if seed is None else str(seed)

    # Initialize isolated lightweight WebAgentTextEnv per episode sharing the single SimServer
    env.server.user_sessions.clear()
    ep_states: list[dict[str, Any]] = []
    for pos, g_idx in enumerate(goal_indices):
        ep_env = WebAgentTextEnv(
            observation_mode="text",
            server=env.server,
            session_prefix=f"eval_s{sess_tag}_p{pos}_",
            seed=0,
        )
        env.server.user_sessions.pop(ep_env.session, None)
        obs0, _ = ep_env.reset(session=int(g_idx))

        task_desc = _extract_webshop_task(obs0)
        gspec = parse_webshop_public_goal(task_desc)
        ep_mem = SelfMemoryEpisode(history_length=history_length, schema=memory_schema)
        ep_mem.reset(obs0, task=task_desc)
        ks = new_webshop_public_fact_store()
        update_webshop_public_facts(ks, obs0, "", gspec, is_turn_zero=True)

        ep_states.append(
            {
                "goal_idx": int(g_idx),
                "asin": str(env.server.goals[g_idx]["asin"]).upper(),
                "unseen_asin": str(env.server.goals[g_idx]["asin"]).upper() not in train_asins,
                "ep_env": ep_env,
                "obs": obs0,
                "avail": ep_env.get_available_actions(),
                "task": task_desc,
                "gspec": gspec,
                "mem": ep_mem,
                "ks": ks,
                "done": False,
                "score": 0.0,
                "won": False,
                "traj": [],
            }
        )

    for step_i in range(max_steps):
        active = [ep for ep in ep_states if not ep["done"]]
        if not active:
            break

        prompts_chat: list[str] = []
        user_prompts: list[str] = []
        for ep in active:
            avail_str = _format_webshop_actions(ep["avail"])
            ctx = ep["mem"].get_recent_context()
            if is_self_mem:
                prev_mem_prompt = ep["mem"].render()
                if clear_selected_in_prev_mem and prev_mem_prompt:
                    prev_mem_prompt = re.sub(r"(selected=)[^\n;]*", r"\1none", prev_mem_prompt, count=1)
                up = render_webshop_self_memory_prompt(
                    task_description=ep["task"],
                    step_count=0 if step_i == 0 else ctx["step_count"],
                    history_length=0 if step_i == 0 else ctx["history_length"],
                    action_history="" if step_i == 0 else ctx["action_history"],
                    current_observation=ep["obs"],
                    available_actions=avail_str,
                    previous_memory="" if step_i == 0 else prev_mem_prompt,
                    schema=memory_schema,
                )
            elif step_i == 0 or history_length <= 0:
                up = WEBSHOP_TEMPLATE_NO_HIS.format(
                    current_observation=ep["obs"],
                    available_actions=avail_str,
                )
            else:
                up = WEBSHOP_TEMPLATE.format(
                    task_description=ep["task"],
                    step_count=ctx["step_count"],
                    history_length=ctx["history_length"],
                    action_history=ctx["action_history"],
                    current_step=ctx["step_count"] + 1,
                    current_observation=ep["obs"],
                    available_actions=avail_str,
                )

            # Apply exact left-truncation if prompt exceeds `max_prompt_tokens`
            chat_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": up}],
                tokenize=False,
                add_generation_prompt=True,
            )
            tok_ids = tokenizer.encode(chat_str, add_special_tokens=False)
            if len(tok_ids) > max_prompt_tokens:
                tok_ids = tok_ids[-max_prompt_tokens:]
                chat_str = tokenizer.decode(tok_ids, skip_special_tokens=False)
            user_prompts.append(up)
            prompts_chat.append(chat_str)

        outputs = llm.generate(prompts_chat, sp, use_tqdm=False)
        raw_resps = [o.outputs[0].text for o in outputs]
        proj_actions, proj_valids = webshop_projection(list(raw_resps), require_memory=is_self_mem)

        for ep, raw_r, act_str, act_ok in zip(active, raw_resps, proj_actions, proj_valids):
            prev_eff_mem = ep["mem"].render()
            prev_req_chk = set(ep["ks"]["left_inspected_asins"] & ep["ks"]["hard_disqualified_asins"])
            gt_item_now = str(ep["ks"]["current_asin"] or "")
            gt_sel_now = set(ep["ks"]["selected_options"].values()) if gt_item_now else set()

            next_obs, reward, done, _ = ep["ep_env"].step(act_str)
            next_avail = (
                ep["ep_env"].get_available_actions()
                if not done
                else {"has_search_bar": False, "clickables": []}
            )

            ep["mem"].update(act_str, next_obs, raw_response=raw_r)
            cur_eff_mem = ep["mem"].render()
            mem_valid = bool(ep["mem"].last_memory_valid) if is_self_mem else True

            ev = update_webshop_public_facts(
                ep["ks"],
                obs_text=next_obs,
                executed_action=act_str,
                goal_spec=ep["gspec"],
                prompt_text=f"Your admissible actions of the current situation are: [{_format_webshop_actions(next_avail)}].",
                is_turn_zero=False,
            )

            ep["traj"].append(
                {
                    "step": step_i + 1,
                    "action": act_str,
                    "is_action_valid": bool(act_ok),
                    "is_memory_valid": mem_valid,
                    "prev_memory": prev_eff_mem,
                    "effective_memory": cur_eff_mem,
                    "raw_response": raw_r,
                    "gt_item_before_act": gt_item_now,
                    "gt_selected_before_act": sorted(gt_sel_now),
                    "prev_req_checked": sorted(prev_req_chk),
                    "now_req_checked": sorted(ep["ks"]["left_inspected_asins"] & ep["ks"]["hard_disqualified_asins"]),
                    "dup_search": bool(ev["is_duplicate_or_zero_gain_search"]),
                    "disq_revisit": bool(ev["is_disqualified_item_revisit"]),
                    "reward": float(reward),
                    "done": bool(done),
                }
            )
            ep["obs"] = next_obs
            ep["avail"] = next_avail
            if done:
                ep["done"] = True
                ep["score"] = float(reward)
                ep["won"] = abs(float(reward) - 1.0) < 1e-6

    env.server.user_sessions.clear()

    # Aggregate metrics & diagnostics
    scores = [ep["score"] for ep in ep_states]
    wons = [1.0 if ep["won"] else 0.0 for ep in ep_states]
    steps_list = [len(ep["traj"]) for ep in ep_states]

    seen_scores = [ep["score"] for ep in ep_states if not ep["unseen_asin"]]
    seen_wons = [1.0 if ep["won"] else 0.0 for ep in ep_states if not ep["unseen_asin"]]
    unseen_scores = [ep["score"] for ep in ep_states if ep["unseen_asin"]]
    unseen_wons = [1.0 if ep["won"] else 0.0 for ep in ep_states if ep["unseen_asin"]]

    mem_tot_ge2 = mem_valid_ge2 = 0
    act_tot = act_valid_cnt = 0
    sel_check_tot = sel_exact_ok = 0
    sel_check_all_tot = sel_exact_all_ok = 0
    chk_opps = chk_keep_any_new = chk_keep_all_new = 0
    dup_searches = disq_revisits = 0
    need_opt_buy_cnt = zero_opt_early_buy_cnt = 0
    opt_buckets: dict[int, list[tuple[bool, float]]] = defaultdict(list)

    case_records: list[dict[str, Any]] = []
    for ep in ep_states:
        n_gopts = len(ep["gspec"].get("goal_options") or {})
        opt_buckets[n_gopts].append((bool(ep["won"]), float(ep["score"])))
        if n_gopts >= 1:
            buy_steps = [r for r in ep["traj"] if str(r.get("action", "")).strip().lower() == "click[buy now]"]
            if buy_steps:
                need_opt_buy_cnt += 1
                if len(buy_steps[-1].get("gt_selected_before_act") or []) == 0:
                    zero_opt_early_buy_cnt += 1

        for t_rec in ep["traj"]:
            act_tot += 1
            if t_rec["is_action_valid"]:
                act_valid_cnt += 1
            if t_rec["step"] >= 2:
                mem_tot_ge2 += 1
                if t_rec["is_memory_valid"]:
                    mem_valid_ge2 += 1
            dup_searches += int(t_rec["dup_search"])
            disq_revisits += int(t_rec["disq_revisit"])

            gt_sel = set(t_rec["gt_selected_before_act"])
            if is_self_mem and gt_sel:
                sel_check_all_tot += 1
            if is_self_mem and t_rec["is_memory_valid"]:
                # Parse memory produced AT this step (before `act_str` changed state!)
                cur_st = _extract_prev_ws_state(t_rec["effective_memory"])
                if gt_sel:
                    sel_check_tot += 1
                    if cur_st["sel_vals"] == gt_sel:
                        sel_exact_ok += 1
                        sel_exact_all_ok += 1

                # Check `Checked:` co-retention when previous memory already held >=1 disqualified item
                # and `prev_req_checked` gained a new disqualified item BEFORE this step's memory was generated
                prev_st = _extract_prev_ws_state(t_rec["prev_memory"])
                prev_chk_valid = prev_st["chk_set"]
                newly_disq_before = set(t_rec["prev_req_checked"]) - prev_chk_valid
                if prev_chk_valid and newly_disq_before:
                    chk_opps += 1
                    if (cur_st["chk_set"] & prev_chk_valid) and newly_disq_before.issubset(cur_st["chk_set"]):
                        chk_keep_any_new += 1
                    if prev_chk_valid.issubset(cur_st["chk_set"]) and newly_disq_before.issubset(cur_st["chk_set"]):
                        chk_keep_all_new += 1

        case_records.append(
            {
                "goal_idx": ep["goal_idx"],
                "asin": ep["asin"],
                "unseen_asin": ep["unseen_asin"],
                "n_goal_opts": n_gopts,
                "task": ep["task"],
                "won": ep["won"],
                "score": round(ep["score"], 4),
                "steps": len(ep["traj"]),
                "trajectory": ep["traj"],
            }
        )

    multi_pairs = [x for k, lst in opt_buckets.items() if k >= 2 for x in lst]
    by_n_opts = {}
    for k in sorted(set(opt_buckets.keys()) | {0, 1, 2, 3}):
        lst = opt_buckets.get(k, [])
        n_b = len(lst)
        won_b = sum(1 for w, _ in lst if w)
        by_n_opts[str(k)] = {
            "n": n_b,
            "won": won_b,
            "sr_pct": round(100.0 * won_b / n_b, 2) if n_b else 0.0,
            "avg_score_pct": round(100.0 * float(np.mean([s for _, s in lst])), 2) if n_b else 0.0,
        }

    summary = {
        "n_episodes": n_eps,
        "sr_pct": round(100.0 * float(np.mean(wons)), 2),
        "n_won": int(sum(wons)),
        "avg_score_pct": round(100.0 * float(np.mean(scores)), 2),
        "score_ge_08_pct": round(100.0 * float(np.mean([s >= 0.8 for s in scores])), 2),
        "score_ge_05_pct": round(100.0 * float(np.mean([s >= 0.5 for s in scores])), 2),
        "avg_steps": round(float(np.mean(steps_list)), 2),
        "seen_asin": {
            "n": len(seen_scores),
            "sr_pct": round(100.0 * float(np.mean(seen_wons)), 2) if seen_wons else 0.0,
            "avg_score_pct": round(100.0 * float(np.mean(seen_scores)), 2) if seen_scores else 0.0,
        },
        "unseen_asin": {
            "n": len(unseen_scores),
            "sr_pct": round(100.0 * float(np.mean(unseen_wons)), 2) if unseen_wons else 0.0,
            "avg_score_pct": round(100.0 * float(np.mean(unseen_scores)), 2) if unseen_scores else 0.0,
        },
        "multi_opt": {
            "n": len(multi_pairs),
            "won": sum(1 for w, _ in multi_pairs if w),
            "sr_pct": round(100.0 * sum(1 for w, _ in multi_pairs if w) / max(1, len(multi_pairs)), 2) if multi_pairs else 0.0,
            "avg_score_pct": round(100.0 * float(np.mean([s for _, s in multi_pairs])), 2) if multi_pairs else 0.0,
        },
        "by_n_opts": by_n_opts,
        "need_opt_buy_cnt": need_opt_buy_cnt,
        "zero_opt_early_buy_cnt": zero_opt_early_buy_cnt,
        "zero_opt_early_buy_pct": round(100.0 * zero_opt_early_buy_cnt / max(1, need_opt_buy_cnt), 2) if need_opt_buy_cnt else 0.0,
        "action_valid_pct": round(100.0 * act_valid_cnt / max(1, act_tot), 2),
        "mem_valid_ge2_pct": round(100.0 * mem_valid_ge2 / max(1, mem_tot_ge2), 2),
        "selected_opt_exact_acc_pct": round(100.0 * sel_exact_ok / max(1, sel_check_tot), 2) if sel_check_tot else None,
        "selected_opt_checks": sel_check_tot,
        "selected_opt_exact_acc_all_pct": round(100.0 * sel_exact_all_ok / max(1, sel_check_all_tot), 2) if sel_check_all_tot else None,
        "selected_opt_checks_all": sel_check_all_tot,
        "checked_co_retain_opps": chk_opps,
        "checked_co_retain_any_pct": round(100.0 * chk_keep_any_new / max(1, chk_opps), 2) if chk_opps else None,
        "checked_co_retain_all_pct": round(100.0 * chk_keep_all_new / max(1, chk_opps), 2) if chk_opps else None,
        "dup_searches_total": dup_searches,
        "disq_revisits_total": disq_revisits,
    }
    return summary, case_records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model path")
    ap.add_argument("--label", default="WebShopModel")
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--mode", choices=["full", "greedy_only", "greedy_1s"], default="full")
    ap.add_argument("--memory-mode", default="self_memory")
    ap.add_argument("--memory-schema", default="webshop_v3_1")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--history-length", type=int, default=2)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-mem-util", type=float, default=0.65)
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto", help="Inference backend (hf needs no vLLM; ideal for Ascend NPU)")
    ap.add_argument("--hf-batch-size", type=int, default=32, help="Batch size per forward call when using --backend hf")
    ap.add_argument("--enforce-eager", action="store_true", help="Disable torch.compile/CUDA graphs for fast startup")
    ap.add_argument(
        "--clear-selected-in-prev-mem",
        action="store_true",
        help="Counterfactual intervention: replace selected=... with selected=none in Previous Working Memory prompt.",
    )
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--save-cases-dir", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    t0 = time.time()
    payload = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    goal_indices = list(payload["test_indices"] if args.split == "test" else payload["dev_indices"])
    train_asins = {payload["goals"][i]["asin"].upper() for i in payload["train_indices"]}

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    use_hf = args.backend == "hf"
    if args.backend == "auto":
        try:
            import torch
            import vllm  # noqa: F401
            use_hf = not torch.cuda.is_available()
        except ImportError:
            use_hf = True

    if use_hf:
        print(f"[WebShop Eval] Using HuggingFace batched backend (batch_size={args.hf_batch_size})", flush=True)
        llm = _HFLLMWrapper(args.model, tokenizer, batch_size=args.hf_batch_size)
    else:
        from vllm import LLM
        llm = LLM(
            model=args.model,
            tensor_parallel_size=int(args.tp),
            gpu_memory_utilization=float(args.gpu_mem_util),
            max_model_len=4864,
            enforce_eager=bool(args.enforce_eager),
            trust_remote_code=False,
        )

    from web_agent_site.envs import WebAgentTextEnv

    env = WebAgentTextEnv(observation_mode="text", num_products=None, seed=0)
    _apply_canonical_split(env, payload)

    if args.mode == "greedy_only":
        specs = [("greedy", 0.0, 0)]
    elif args.mode == "greedy_1s":
        specs = [("greedy", 0.0, 0), ("t04_s0", 0.4, 0)]
    else:
        specs = [("greedy", 0.0, 0), ("t04_s0", 0.4, 0), ("t04_s1", 0.4, 1), ("t04_s2", 0.4, 2)]

    runs: dict[str, Any] = {}
    for sp_name, temp, sd in specs:
        ts = time.time()
        summ, cases = evaluate_single_spec(
            llm=llm,
            tokenizer=tokenizer,
            env=env,
            goal_indices=goal_indices,
            train_asins=train_asins,
            temperature=temp,
            seed=sd,
            max_steps=args.max_steps,
            history_length=args.history_length,
            memory_mode=args.memory_mode,
            memory_schema=args.memory_schema,
            clear_selected_in_prev_mem=bool(args.clear_selected_in_prev_mem),
        )
        summ["wall_sec"] = round(time.time() - ts, 1)
        runs[sp_name] = summ
        print(
            f"[{args.label} | {args.split} ({len(goal_indices)}) | {sp_name}] "
            f"SR={summ['sr_pct']:.2f}% ({summ['n_won']}/{summ['n_episodes']}) | "
            f"Score={summ['avg_score_pct']:.2f} | MultiOptSR={summ['multi_opt']['sr_pct']:.2f}% | "
            f"ZeroOptBuy={summ['zero_opt_early_buy_pct']:.1f}% | Steps={summ['avg_steps']:.2f} | "
            f"MemValid={summ['mem_valid_ge2_pct']:.1f}% | OptAcc(all/valid)={summ['selected_opt_exact_acc_all_pct']}%/{summ['selected_opt_exact_acc_pct']}% | "
            f"{summ['wall_sec']}s",
            flush=True,
        )
        if args.save_cases_dir:
            cdir = Path(args.save_cases_dir) / f"{args.split}_{sp_name}"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

    s_keys = [k for k in ("t04_s0", "t04_s1", "t04_s2") if k in runs]
    agg_3s = None
    if s_keys:
        agg_3s = {
            "n_seeds": len(s_keys),
            "sr_mean": round(float(np.mean([runs[k]["sr_pct"] for k in s_keys])), 2),
            "sr_std": round(float(np.std([runs[k]["sr_pct"] for k in s_keys])), 2),
            "score_mean": round(float(np.mean([runs[k]["avg_score_pct"] for k in s_keys])), 2),
            "score_std": round(float(np.std([runs[k]["avg_score_pct"] for k in s_keys])), 2),
            "steps_mean": round(float(np.mean([runs[k]["avg_steps"] for k in s_keys])), 2),
            "unseen_sr_mean": round(float(np.mean([runs[k]["unseen_asin"]["sr_pct"] for k in s_keys])), 2),
            "unseen_score_mean": round(float(np.mean([runs[k]["unseen_asin"]["avg_score_pct"] for k in s_keys])), 2),
            "seen_sr_mean": round(float(np.mean([runs[k]["seen_asin"]["sr_pct"] for k in s_keys])), 2),
            "seen_score_mean": round(float(np.mean([runs[k]["seen_asin"]["avg_score_pct"] for k in s_keys])), 2),
        }

    result_obj = {
        "label": args.label,
        "model": args.model,
        "split": args.split,
        "n_episodes": len(goal_indices),
        "memory_mode": args.memory_mode,
        "memory_schema": args.memory_schema,
        "total_wall_sec": round(time.time() - t0, 1),
        "greedy": runs.get("greedy"),
        "t04_summary": agg_3s,
        "runs": runs,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    g = runs.get("greedy", {})
    by_o = g.get("by_n_opts", {})
    s_first = runs.get(s_keys[0], {}) if s_keys else {}
    md = [
        f"# WebShop Goal & Spec-Combination Disjoint Evaluation: `{args.label}` (`split={args.split}`, `N={len(goal_indices)}`)",
        "",
        "| Metric | Greedy (`t=0.0`) | `t=0.4` Sampling |",
        "|---|---:|---:|",
        f"| **Success Rate (`score==1.0`)** | **{g.get('sr_pct', '—')}%** (`{g.get('n_won', '—')}/{len(goal_indices)}`) | **{agg_3s['sr_mean']} ± {agg_3s['sr_std']}%** ({agg_3s['n_seeds']}s) |" if agg_3s else f"| **Success Rate** | **{g.get('sr_pct', '—')}%** | — |",
        f"| **Average Task Score (`x100`)** | **{g.get('avg_score_pct', '—')}** | **{agg_3s['score_mean']} ± {agg_3s['score_std']}** |" if agg_3s else f"| **Average Task Score** | **{g.get('avg_score_pct', '—')}** | — |",
        f"| **Multi-Option SR (`n_opts>=2`)** (`N={g.get('multi_opt', {}).get('n', 0)}`) | **{g.get('multi_opt', {}).get('sr_pct', '—')}%** (`{g.get('multi_opt', {}).get('won', 0)}/{g.get('multi_opt', {}).get('n', 0)}`) | {s_first.get('multi_opt', {}).get('sr_pct', '—')}% |" if s_keys else f"| **Multi-Option SR (`n_opts>=2`)** (`N={g.get('multi_opt', {}).get('n', 0)}`) | **{g.get('multi_opt', {}).get('sr_pct', '—')}%** (`{g.get('multi_opt', {}).get('won', 0)}/{g.get('multi_opt', {}).get('n', 0)}`) | — |",
        f"| **Zero-Opt Early Buy (`n_opts>=1`)** | **{g.get('zero_opt_early_buy_pct', '—')}%** (`{g.get('zero_opt_early_buy_cnt', 0)}/{g.get('need_opt_buy_cnt', 0)}`) | {s_first.get('zero_opt_early_buy_pct', '—')}% |" if s_keys else f"| **Zero-Opt Early Buy (`n_opts>=1`)** | **{g.get('zero_opt_early_buy_pct', '—')}%** (`{g.get('zero_opt_early_buy_cnt', 0)}/{g.get('need_opt_buy_cnt', 0)}`) | — |",
        f"| **Seen-ASIN SR / Score** (`N={g.get('seen_asin', {}).get('n', 0)}`) | {g.get('seen_asin', {}).get('sr_pct', '—')}% / {g.get('seen_asin', {}).get('avg_score_pct', '—')} | {agg_3s['seen_sr_mean']}% / {agg_3s['seen_score_mean']} |" if agg_3s else "",
        f"| **Unseen-ASIN SR / Score** (`N={g.get('unseen_asin', {}).get('n', 0)}`) | {g.get('unseen_asin', {}).get('sr_pct', '—')}% / {g.get('unseen_asin', {}).get('avg_score_pct', '—')} | {agg_3s['unseen_sr_mean']}% / {agg_3s['unseen_score_mean']} |" if agg_3s else "",
        f"| **Avg Steps** | {g.get('avg_steps', '—')} | {agg_3s['steps_mean'] if agg_3s else '—'} |",
        f"| **Memory Valid (`step>=2`)** | **{g.get('mem_valid_ge2_pct', '—')}%** | — |",
        f"| **Hidden `selected=` Exact Acc (All / ValidMem)** | **{g.get('selected_opt_exact_acc_all_pct', '—')}%** (`N={g.get('selected_opt_checks_all', 0)}`) / {g.get('selected_opt_exact_acc_pct', '—')}% (`N={g.get('selected_opt_checks', 0)}`) | — |",
        f"| **`Checked:` Co-Retention (Any/All)** | {g.get('checked_co_retain_any_pct', '—')}% / {g.get('checked_co_retain_all_pct', '—')}% (`N={g.get('checked_co_retain_opps', 0)}`) | — |",
        f"| **Dup Searches / Disq Revisits** | {g.get('dup_searches_total', 0)} / {g.get('disq_revisits_total', 0)} | — |",
        "",
        "### Greedy Breakdown by Required Options (`n_opts`)",
        "| `n_opts` | N | Won | SR (%) | Avg Score (`×100`) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for ok_k in ("0", "1", "2", "3"):
        b = by_o.get(ok_k, {"n": 0, "won": 0, "sr_pct": 0.0, "avg_score_pct": 0.0})
        md.append(f"| {ok_k} | {b['n']} | {b['won']} | {b['sr_pct']:.2f}% | {b['avg_score_pct']:.2f} |")
    Path(args.out_md).write_text("\n".join([x for x in md if x != ""]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
