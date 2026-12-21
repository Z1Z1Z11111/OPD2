#!/usr/bin/env python3
"""Unit tests for WebShop `webshop_v3_1` schema, zero-Oracle `K_t`, and `F-RE` dual-channel credit."""
from __future__ import annotations

from pathlib import Path
import os
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl/hiper"))

import numpy as np
import torch
from transformers import AutoTokenizer

try:
    from verl import DataProto
except ModuleNotFoundError:
    class _MiniDataProto:
        def __init__(self, batch: dict, non_tensor_batch: dict):
            self.batch = batch
            self.non_tensor_batch = non_tensor_batch
            self.meta_info = {}

        def __len__(self) -> int:
            return int(next(iter(self.batch.values())).shape[0])

        @classmethod
        def from_dict(cls, tensors: dict, non_tensors: dict | None = None):
            return cls(dict(tensors), dict(non_tensors or {}))

    verl_stub = types.ModuleType("verl")
    verl_stub.__path__ = [str(ROOT / "rl/hiper/verl")]
    verl_stub.DataProto = _MiniDataProto
    sys.modules["verl"] = verl_stub
    DataProto = _MiniDataProto

try:
    import tensordict  # noqa: F401
except ModuleNotFoundError:
    td_stub = types.ModuleType("tensordict")
    td_stub.TensorDict = dict
    sys.modules["tensordict"] = td_stub

from agent_system.memory.self_memory import validate_memory_text, validate_webshop_v3_1_memory
from verl.trainer.ppo.fact_credit import apply_fact_memory_credit
from verl.trainer.ppo.mem_branch import find_memory_token_span
from verl.trainer.ppo.progress_credit import apply_progress_credit, apply_unsegmented_broadcast_credit
from verl.trainer.ppo.webshop_credit import (
    compute_webshop_goal_potential,
    new_webshop_public_fact_store,
    parse_webshop_public_goal,
    synthesize_webshop_v3_1_memory,
    update_webshop_public_facts,
)

CKPT_TOK = Path(
    os.environ.get("TEST_TOKENIZER_PATH")
    or os.environ.get("MODEL_PATH")
    or str(ROOT / "models/Qwen2.5-1.5B-Instruct")
)


def _resp(mem_lines: str, think: str, act: str) -> str:
    return f"<memory>\n{mem_lines}\n</memory>\n<think>{think}</think>\n<action>{act}</action>"


def _build_batch(tokenizer, rows: list[dict]) -> DataProto:
    enc = [tokenizer.encode(r["response"], add_special_tokens=False) for r in rows]
    max_r = max(len(x) for x in enc) + 4
    l_p = 8
    pad_id = tokenizer.pad_token_id or 0
    bsz = len(rows)

    prompts = torch.full((bsz, l_p), pad_id, dtype=torch.long)
    responses = torch.full((bsz, max_r), pad_id, dtype=torch.long)
    attn = torch.zeros((bsz, l_p + max_r), dtype=torch.long)
    attn[:, :l_p] = 1
    rmask = torch.zeros((bsz, max_r), dtype=torch.long)
    adv = torch.zeros((bsz, max_r), dtype=torch.float32)

    for i, (r, ids) in enumerate(zip(rows, enc)):
        L = len(ids)
        responses[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn[i, l_p : l_p + L] = 1
        rmask[i, :L] = 1
        adv[i, :L] = float(r.get("base_adv", 0.0))

    tensors = {
        "prompts": prompts,
        "responses": responses,
        "attention_mask": attn,
        "response_mask": rmask,
        "advantages": adv,
    }
    non_tensors = {
        "uid": np.array([r.get("uid", "g0") for r in rows], dtype=object),
        "traj_uid": np.array([r.get("traj_uid", "t0") for r in rows], dtype=object),
        "turn_idx": np.array([int(r.get("turn_idx", 0)) for r in rows], dtype=np.int32),
        "anchor_obs": np.array([r.get("anchor_obs", "") for r in rows], dtype=object),
        "prev_memory": np.array([r.get("prev_memory", "") for r in rows], dtype=object),
        "prev_action": np.array([r.get("prev_action", "") for r in rows], dtype=object),
        "executed_action": np.array([r.get("executed_action", "") for r in rows], dtype=object),
        "prompt_text": np.array([r.get("prompt_text", "") for r in rows], dtype=object),
        "rewards": np.array([float(r.get("reward", 0.0)) for r in rows], dtype=object),
        "episode_rewards": np.array([float(r.get("ep_reward", 0.0)) for r in rows], dtype=object),
        "is_action_valid": np.array([bool(r.get("is_action_valid", True)) for r in rows], dtype=bool),
        "is_no_effect": np.array([bool(r.get("is_no_effect", False)) for r in rows], dtype=bool),
        "is_adjust_copy": np.array([bool(r.get("is_adjust_copy", False)) for r in rows], dtype=bool),
    }
    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)


def _dec_mean(batch: DataProto, tok, idx: int) -> float:
    L = int(batch.batch["response_mask"][idx].sum().item())
    ids = batch.batch["responses"][idx, :L].tolist()
    ms = find_memory_token_span(ids, tok)
    assert ms is not None
    _, e_idx = ms
    return float(batch.batch["advantages"][idx, e_idx:L].mean().item())


def _mem_mean(batch: DataProto, tok, idx: int) -> float:
    L = int(batch.batch["response_mask"][idx].sum().item())
    ids = batch.batch["responses"][idx, :L].tolist()
    ms = find_memory_token_span(ids, tok)
    assert ms is not None
    s_idx, e_idx = ms
    return float(batch.batch["advantages"][idx, s_idx:e_idx].mean().item())


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(CKPT_TOK), local_files_only=True)

    # 1) Schema validator tests (single-source invariant, comma-in-option support, dual-write block)
    ok_m = (
        "Status: target=jeans | color:coal grey, size:36w x 32l | <$80.00; item=b07gyww3ny; "
        "selected=color=pastel, chrome base, size=36w x 32l\n"
        "Entities: b01msp2b0i [price=$63.05]\n"
        "Checked: b09nnmv9ln"
    )
    assert validate_memory_text(ok_m, schema="webshop_v3_1")[0], validate_webshop_v3_1_memory(ok_m)
    assert not validate_webshop_v3_1_memory(
        "Status: target=jeans; item=none; selected=color=black\nEntities: none\nChecked: none"
    )[0]
    assert not validate_webshop_v3_1_memory(
        "Status: target=jeans; item=b07gyww3ny; selected=none\nEntities: b07gyww3ny [price=$40.00]\nChecked: none"
    )[0]
    assert not validate_webshop_v3_1_memory(
        "Status: target=jeans; item=none; selected=none\nEntities: b07gyww3ny [price=$40.00]\nChecked: b07gyww3ny"
    )[0]

    # 2) Public fact store K_t + conjunctive viable-item potential Phi (anti-farming)
    goal_ins = (
        "Find me straight leg men's jeans with arch support with color: coal grey, "
        "and size: 36w x 32l, and price lower than 80.00 dollars"
    )
    gspec = parse_webshop_public_goal(goal_ins)
    assert gspec["price_upper"] == 80.0 and gspec["goal_options"] == {"color": "coal grey", "size": "36w x 32l"}

    obs_idx = f"WebShop [SEP] Instruction: [SEP] {goal_ins} [SEP] Search"
    obs_res = (
        f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] Page 1 (Total results: 50) [SEP] Next > "
        "[SEP] B09NNMV9LN [SEP] Wrong Shirt [SEP] $19.99 "
        "[SEP] B08STRADDL [SEP] Straddle Jeans [SEP] $65.00 to $95.00 "
        "[SEP] B07GYWW3NY [SEP] True Jeans [SEP] $59.99"
    )
    # Wrong item: price ok ($19.99 <= $80), has `coal grey` BUT lacks `36w x 32l` -> MUST be disqualified & Phi == 0!
    obs_wrong_item = (
        f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] < Prev "
        "[SEP] color [SEP] coal grey [SEP] red [SEP] size [SEP] medium [SEP] large "
        "[SEP] Wrong Shirt [SEP] Price: $19.99 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
    )
    obs_feat = f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] < Prev [SEP] 100% denim"
    obs_true_item = (
        f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] < Prev "
        "[SEP] color [SEP] coal grey [SEP] black [SEP] size [SEP] 34w x 32l [SEP] 36w x 32l "
        "[SEP] True Jeans [SEP] Price: $59.99 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
    )

    ks = new_webshop_public_fact_store()
    update_webshop_public_facts(ks, obs_idx, "", gspec, is_turn_zero=True)
    update_webshop_public_facts(ks, obs_res, "search[mens jeans]", gspec)
    assert "b07gyww3ny" in ks["viable_result_asins"]
    assert "b08straddl" not in ks["viable_result_asins"] and "b08straddl" not in ks["hard_disqualified_asins"]

    update_webshop_public_facts(ks, obs_wrong_item, "click[b09nnmv9ln]", gspec)
    assert "b09nnmv9ln" in ks["hard_disqualified_asins"]
    update_webshop_public_facts(ks, obs_wrong_item, "click[coal grey]", gspec)
    # Even after clicking matching `coal grey`, missing `36w x 32l` on wrong item -> Phi MUST remain 0.0!
    assert compute_webshop_goal_potential(ks, gspec, step_won=False) == 0.0

    # Subpage visit & < prev preserves selected_options; < prev from item to results clears & moves to Checked
    update_webshop_public_facts(ks, obs_feat, "click[features]", gspec)
    assert ks["selected_options"] == {"color": "coal grey"}
    update_webshop_public_facts(ks, obs_wrong_item, "click[< prev]", gspec)
    assert ks["selected_options"] == {"color": "coal grey"}
    update_webshop_public_facts(ks, obs_res, "click[< prev]", gspec)
    assert ks["current_asin"] == "" and ks["selected_options"] == {}
    assert "b09nnmv9ln" in ks["left_inspected_asins"]
    syn_m = synthesize_webshop_v3_1_memory(ks, gspec)
    assert "b09nnmv9ln" in syn_m.splitlines()[2] and "b07gyww3ny" in syn_m.splitlines()[1], syn_m

    # M=0 optionless task: entering budget-ok item MUST return Phi == 0.0 (no 0.5 loophole!)
    gspec_m0 = parse_webshop_public_goal("Find me Bluetooth speaker, and price lower than 50.00 dollars")
    assert len(gspec_m0["goal_options"]) == 0
    ks_m0 = new_webshop_public_fact_store()
    obs_m0_item = "Instruction: [SEP] Find me Bluetooth speaker, and price lower than 50.00 dollars [SEP] Back to Search [SEP] < Prev [SEP] Speaker [SEP] Price: $25.00 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
    update_webshop_public_facts(ks_m0, obs_m0_item, "click[b012345678]", gspec_m0)
    assert compute_webshop_goal_potential(ks_m0, gspec_m0, step_won=False) == 0.0
    assert compute_webshop_goal_potential(ks_m0, gspec_m0, step_won=True) == 1.0

    # 3) Codex Point #1: Fact truthfulness vs Decision progress when clicking WRONG option (`black` instead of `coal grey`)
    m0 = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: none"
    m1 = "Status: target=jeans; item=none; selected=none\nEntities: b07gyww3ny [price=$59.99]\nChecked: none"
    m2 = "Status: target=jeans; item=b07gyww3ny; selected=none\nEntities: none\nChecked: none"
    m3_truthful_wrong = "Status: target=jeans; item=b07gyww3ny; selected=color=black\nEntities: none\nChecked: none"
    m3_halluc_right = "Status: target=jeans; item=b07gyww3ny; selected=color=coal grey\nEntities: none\nChecked: none"

    rows_truth = [
        {"uid": "g_tr", "traj_uid": "tr_truth", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[jeans]", "response": _resp(m0, "s", "search[jeans]")},
        {"uid": "g_tr", "traj_uid": "tr_truth", "turn_idx": 1, "base_adv": 0.0, "prev_memory": m0, "prev_action": "search[jeans]", "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(m1, "open", "click[b07gyww3ny]")},
        {"uid": "g_tr", "traj_uid": "tr_truth", "turn_idx": 2, "base_adv": 0.0, "prev_memory": m1, "prev_action": "click[b07gyww3ny]", "anchor_obs": obs_true_item, "executed_action": "click[black]", "response": _resp(m2, "click wrong color", "click[black]")},
        {"uid": "g_tr", "traj_uid": "tr_truth", "turn_idx": 3, "base_adv": 0.0, "prev_memory": m2, "prev_action": "click[black]", "anchor_obs": obs_true_item, "executed_action": "click[coal grey]", "response": _resp(m3_truthful_wrong, "fix color", "click[coal grey]")},
        {"uid": "g_tr", "traj_uid": "tr_lie", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[jeans]", "response": _resp(m0, "s", "search[jeans]")},
        {"uid": "g_tr", "traj_uid": "tr_lie", "turn_idx": 1, "base_adv": 0.0, "prev_memory": m0, "prev_action": "search[jeans]", "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(m1, "open", "click[b07gyww3ny]")},
        {"uid": "g_tr", "traj_uid": "tr_lie", "turn_idx": 2, "base_adv": 0.0, "prev_memory": m1, "prev_action": "click[b07gyww3ny]", "anchor_obs": obs_true_item, "executed_action": "click[black]", "response": _resp(m2, "click wrong color", "click[black]")},
        {"uid": "g_tr", "traj_uid": "tr_lie", "turn_idx": 3, "base_adv": 0.0, "prev_memory": m2, "prev_action": "click[black]", "anchor_obs": obs_true_item, "executed_action": "click[36w x 32l]", "response": _resp(m3_halluc_right, "lied in mem", "click[36w x 32l]")},
    ]
    b_tr = _build_batch(tok, rows_truth)
    fc_res = apply_fact_memory_credit(
        b_tr,
        tok,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
        memory_schema="webshop_v3_1",
        env_name="Webshop",
    )
    assert fc_res["fact_credit/act_adv_max_diff"] == 0.0, fc_res
    assert _mem_mean(b_tr, tok, 3) > 0.05, f"Truthful wrong option should get positive A_fact: {_mem_mean(b_tr, tok, 3)}"
    assert _mem_mean(b_tr, tok, 7) < -0.05, f"Hallucinated right option should get negative A_fact: {_mem_mean(b_tr, tok, 7)}"

    # 4) Checked omit gate (`skip_pos`) & retention protection
    obs_wrong2 = obs_wrong_item.replace("Wrong Shirt", "Wrong Shirt 2").replace("$19.99", "$99.00")
    obs_res2 = obs_res + " [SEP] B09OVER999 [SEP] Overpriced [SEP] $99.00"
    mc_prev = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: b09nnmv9ln"
    mc_keep = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: b09nnmv9ln, b09over999"
    mc_drop = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: b09over999"
    rows_chk = [
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 0, "base_adv": -0.3, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "response": _resp(m0, "s", "search[jeans]")},
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 1, "base_adv": -0.3, "prev_memory": m0, "prev_action": "search[jeans]", "anchor_obs": obs_res2, "response": _resp(m0, "c1", "click[b09nnmv9ln]")},
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 2, "base_adv": -0.3, "prev_memory": m0, "prev_action": "click[b09nnmv9ln]", "anchor_obs": obs_wrong_item, "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "back", "click[< prev]")},
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 3, "base_adv": -0.3, "prev_memory": "Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "prev_action": "click[< prev]", "anchor_obs": obs_res2, "response": _resp(mc_prev, "c2", "click[b09over999]")},
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 4, "base_adv": -0.3, "prev_memory": mc_prev, "prev_action": "click[b09over999]", "anchor_obs": obs_wrong2, "response": _resp("Status: target=jeans; item=b09over999; selected=none\nEntities: none\nChecked: b09nnmv9ln", "back2", "click[< prev]")},
        {"uid": "gc", "traj_uid": "tc_keep", "turn_idx": 5, "base_adv": -0.3, "prev_memory": "Status: target=jeans; item=b09over999; selected=none\nEntities: none\nChecked: b09nnmv9ln", "prev_action": "click[< prev]", "anchor_obs": obs_res2, "response": _resp(mc_keep, "good retain", "click[b07gyww3ny]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 0, "base_adv": -0.3, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "response": _resp(m0, "s", "search[jeans]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 1, "base_adv": -0.3, "prev_memory": m0, "prev_action": "search[jeans]", "anchor_obs": obs_res2, "response": _resp(m0, "c1", "click[b09nnmv9ln]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 2, "base_adv": -0.3, "prev_memory": m0, "prev_action": "click[b09nnmv9ln]", "anchor_obs": obs_wrong_item, "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "back", "click[< prev]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 3, "base_adv": -0.3, "prev_memory": "Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "prev_action": "click[< prev]", "anchor_obs": obs_res2, "response": _resp(mc_prev, "c2", "click[b09over999]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 4, "base_adv": -0.3, "prev_memory": mc_prev, "prev_action": "click[b09over999]", "anchor_obs": obs_wrong2, "response": _resp("Status: target=jeans; item=b09over999; selected=none\nEntities: none\nChecked: b09nnmv9ln", "back2", "click[< prev]")},
        {"uid": "gc", "traj_uid": "tc_drop", "turn_idx": 5, "base_adv": -0.3, "prev_memory": "Status: target=jeans; item=b09over999; selected=none\nEntities: none\nChecked: b09nnmv9ln", "prev_action": "click[< prev]", "anchor_obs": obs_res2, "response": _resp(mc_drop, "dropped old", "click[b07gyww3ny]")},
    ]
    b_chk = _build_batch(tok, rows_chk)
    fc_chk = apply_fact_memory_credit(
        b_chk,
        tok,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True, "checked_omit_new_mode": "skip_pos"},
        memory_schema="webshop_v3_1",
        env_name="Webshop",
    )
    assert fc_chk["fact_credit/n_chk_omit_gated"] == 1.0, fc_chk
    assert _mem_mean(b_chk, tok, 5) > _mem_mean(b_chk, tok, 11) + 0.10, (_mem_mean(b_chk, tok, 5), _mem_mean(b_chk, tok, 11))

    # 5) Channel 2 F-RE: viable comparison return allowed vs disqualified revisit & zero-gain synonym search masked + 0/8 all-fail info-gain explore
    rows_prog = [
        # Winning rollout with 1 synonym zero-gain search + 1 disqualified revisit + comparison return to viable item
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 0, "base_adv": 0.5, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[jeans]", "response": _resp(m0, "s1", "search[jeans]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 1, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "search[men straight jeans]", "response": _resp(m1, "synonym same results", "search[men straight jeans]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 2, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "check wrong", "click[b09nnmv9ln]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 3, "base_adv": 0.5, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "back", "click[< prev]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 4, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(mc_prev, "aimless revisit wrong", "click[b09nnmv9ln]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 5, "base_adv": 0.5, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "back2", "click[< prev]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 6, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(mc_prev, "open viable", "click[b07gyww3ny]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 7, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[< prev]", "response": _resp(m2, "back to compare", "click[< prev]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 8, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(m1, "purposeful return viable", "click[b07gyww3ny]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 9, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[coal grey]", "response": _resp(m2, "opt1", "click[coal grey]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 10, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[36w x 32l]", "response": _resp(m2, "opt2", "click[36w x 32l]")},
        {"uid": "gp", "traj_uid": "pw", "turn_idx": 11, "base_adv": 0.5, "anchor_obs": obs_true_item, "reward": 10.0, "ep_reward": 10.0, "executed_action": "click[buy now]", "response": _resp(m2, "buy", "click[buy now]")},
        # Paired failing rollouts (realistic rollout.n group so winning search steps have u > mu_g)
        *[
            {"uid": "gp", "traj_uid": pf_id, "turn_idx": t_i, "base_adv": -0.5, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx if t_i == 0 else obs_res, "executed_action": "search[shirts]", "is_no_effect": (t_i > 0), "response": _resp(m0 if t_i == 0 else m1, "fail", "search[shirts]")}
            for pf_id in ("pf1", "pf2")
            for t_i in range(12)
        ],
    ]
    bp = _build_batch(tok, rows_prog)
    mp = apply_progress_credit(
        bp,
        tok,
        {"lambda_prog": 0.5, "gamma": 0.85, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 5},
        env_name="Webshop",
    )
    assert mp["progress_credit/mem_adv_max_diff"] == 0.0, mp
    assert mp["progress_credit/n_revisit_pos_masked"] == 2.0, mp
    assert abs(_dec_mean(bp, tok, 1) - 0.5) < 1e-6, "Zero-gain synonym search should have positive delta_prog masked!"
    assert abs(_dec_mean(bp, tok, 4) - 0.5) < 1e-6, "Disqualified Checked revisit should have positive delta_prog masked!"
    assert _dec_mean(bp, tok, 8) > 0.5 + 1e-4, "Purposeful return to viable candidate must NOT be masked!"

    # 6) 0/8 All-Fail group (`std_g == 0.0`, `base_adv == 0.0`, `phi_hwm == 0.0`): info-gain explore vs synonym search
    rows_af = [
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[shirts]", "response": _resp(m0, "s1 new results", "search[shirts]")},
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "search[tee shirts]", "response": _resp(m1, "s2 same results -> 0", "search[tee shirts]")},
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "first inspect item -> +0.10", "click[b09nnmv9ln]")},
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "back -> 0", "click[< prev]")},
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(mc_prev, "revisit -> 0", "click[b09nnmv9ln]")},
        {"uid": "g_ws_af", "traj_uid": "af", "turn_idx": 5, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[red]", "response": _resp("Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none", "end", "click[red]")},
    ]
    b_af = _build_batch(tok, rows_af)
    m_af = apply_progress_credit(
        b_af,
        tok,
        {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 5},
        env_name="Webshop",
    )
    assert m_af["progress_credit/mem_adv_max_diff"] == 0.0, m_af
    assert m_af["progress_credit/n_explore_bonus_rows"] == 2.0, m_af
    for idx_r, exp_v in enumerate([0.10, 0.0, 0.10, 0.0, 0.0, 0.0]):
        got_v = _dec_mean(b_af, tok, idx_r)
        assert abs(got_v - exp_v) < 1e-6, (idx_r, exp_v, got_v)

    # 7) Unsegmented broadcast Arm G budget conservation on WebShop
    b_ug = _build_batch(tok, rows_prog)
    m_ug = apply_unsegmented_broadcast_credit(
        b_ug,
        tok,
        fc_cfg={"enable": True, "mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5},
        prog_cfg={"enable": True, "lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True},
        memory_schema="webshop_v3_1",
        env_name="Webshop",
    )
    assert m_ug["unseg_broadcast/budget_max_err"] < 1e-4, m_ug

    # 8) B1 valid-elimination recovery credit (`elim_recovery_enable`) tests
    obs_done_win = "Thank you for shopping with us! Your score: 1.0"
    obs_disq2 = (
        f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] < Prev "
        "[SEP] color [SEP] blue [SEP] size [SEP] small "
        "[SEP] Wrong Jeans 2 [SEP] Price: $49.99 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
    )
    obs_disq3 = (
        f"Instruction: [SEP] {goal_ins} [SEP] Back to Search [SEP] < Prev "
        "[SEP] color [SEP] green [SEP] size [SEP] small "
        "[SEP] Wrong Jeans 3 [SEP] Price: $49.99 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now"
    )
    obs_res_multi = (
        obs_res
        + " [SEP] B08DISQ002 [SEP] Wrong Jeans 2 [SEP] $49.99"
        + " [SEP] B08DISQ003 [SEP] Wrong Jeans 3 [SEP] $49.99"
    )
    rows_b1_win = [
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 0, "base_adv": 0.5, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "search", "search[mens jeans]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 1, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "open disq", "click[b09nnmv9ln]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 2, "base_adv": 0.5, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m2, "exit disq", "click[< prev]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 3, "base_adv": 0.5, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(mc_prev, "open viable", "click[b07gyww3ny]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 4, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[coal grey]", "response": _resp(m2, "sel color", "click[coal grey]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 5, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[36w x 32l]", "response": _resp(m2, "sel size", "click[36w x 32l]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 6, "base_adv": 0.5, "anchor_obs": obs_true_item, "executed_action": "click[buy now]", "reward": 1.0, "response": _resp(m2, "buy", "click[buy now]")},
        {"uid": "g_b1", "traj_uid": "b1w", "turn_idx": 7, "base_adv": 0.5, "anchor_obs": obs_done_win, "executed_action": "", "reward": 0.0, "response": _resp(m2, "done", "click[buy now]")},
    ]
    b1_cfg_off = {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 5, "elim_recovery_enable": False, "elim_recovery_max_events": 2}
    b1_cfg_on = {**b1_cfg_off, "elim_recovery_enable": True}

    b_b1_off = _build_batch(tok, rows_b1_win)
    m_b1_off = apply_progress_credit(b_b1_off, tok, b1_cfg_off, env_name="Webshop")
    b_b1_on = _build_batch(tok, rows_b1_win)
    m_b1_on = apply_progress_credit(b_b1_on, tok, b1_cfg_on, env_name="Webshop")
    assert m_b1_off["progress_credit/n_elim_recovery_rows"] == 0.0, m_b1_off
    assert m_b1_on["progress_credit/n_elim_recovery_rows"] == 1.0, m_b1_on
    assert m_b1_on["progress_credit/mem_adv_max_diff"] == 0.0, m_b1_on
    for i_r in range(len(rows_b1_win)):
        diff_i = _dec_mean(b_b1_on, tok, i_r) - _dec_mean(b_b1_off, tok, i_r)
        exp_diff = 0.10 if i_r == 2 else 0.0
        assert abs(diff_i - exp_diff) < 1e-6, (i_r, diff_i, exp_diff)

    # 8b) Anti-farming: exit disq -> revisit same disq (no unseen ASIN) -> 0 recovery rows
    rows_b1_revisit = [
        {"uid": "g_b1r", "traj_uid": "b1r", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s", "search[mens jeans]")},
        {"uid": "g_b1r", "traj_uid": "b1r", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "open disq", "click[b09nnmv9ln]")},
        {"uid": "g_b1r", "traj_uid": "b1r", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m2, "exit", "click[< prev]")},
        {"uid": "g_b1r", "traj_uid": "b1r", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(mc_prev, "revisit same", "click[b09nnmv9ln]")},
        {"uid": "g_b1r", "traj_uid": "b1r", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[coal grey]", "response": _resp(m2, "end", "click[coal grey]")},
    ]
    b_b1_rev = _build_batch(tok, rows_b1_revisit)
    m_b1_rev = apply_progress_credit(b_b1_rev, tok, b1_cfg_on, env_name="Webshop")
    assert m_b1_rev["progress_credit/n_elim_recovery_rows"] == 0.0, m_b1_rev

    # 8c) `back to search` -> new query -> unseen ASIN credits the `back to search` exit step
    rows_b1_bts = [
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s1", "search[mens jeans]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "open disq", "click[b09nnmv9ln]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[back to search]", "response": _resp(m2, "bts", "click[back to search]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_idx, "executed_action": "search[straight leg jeans]", "response": _resp(mc_prev, "s2", "search[straight leg jeans]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(mc_prev, "open viable", "click[b07gyww3ny]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 5, "base_adv": 0.0, "anchor_obs": obs_true_item, "executed_action": "click[buy now]", "reward": 1.0, "response": _resp(m2, "buy", "click[buy now]")},
        {"uid": "g_b1b", "traj_uid": "b1b", "turn_idx": 6, "base_adv": 0.0, "anchor_obs": obs_done_win, "executed_action": "", "reward": 0.0, "response": _resp(m2, "done", "click[buy now]")},
    ]
    b_bts_off = _build_batch(tok, rows_b1_bts)
    apply_progress_credit(b_bts_off, tok, b1_cfg_off, env_name="Webshop")
    b_bts_on = _build_batch(tok, rows_b1_bts)
    m_bts_on = apply_progress_credit(b_bts_on, tok, b1_cfg_on, env_name="Webshop")
    assert m_bts_on["progress_credit/n_elim_recovery_rows"] == 1.0, m_bts_on
    assert abs((_dec_mean(b_bts_on, tok, 2) - _dec_mean(b_bts_off, tok, 2)) - 0.10) < 1e-6

    # 8d) Zero-progress switch (`phi_hwm == 0.0`): exit gets +0.10, unseen entry gets +0.10, no double-count (>0.10)
    rows_b1_zp = [
        {"uid": "g_b1z", "traj_uid": "b1z", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s", "search[mens jeans]")},
        {"uid": "g_b1z", "traj_uid": "b1z", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "open disq1", "click[b09nnmv9ln]")},
        {"uid": "g_b1z", "traj_uid": "b1z", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m2, "exit1", "click[< prev]")},
        {"uid": "g_b1z", "traj_uid": "b1z", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b08disq002]", "response": _resp(mc_prev, "open disq2", "click[b08disq002]")},
        {"uid": "g_b1z", "traj_uid": "b1z", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_disq2, "executed_action": "click[blue]", "response": _resp(m2, "end", "click[blue]")},
    ]
    b_zp = _build_batch(tok, rows_b1_zp)
    m_zp = apply_progress_credit(b_zp, tok, b1_cfg_on, env_name="Webshop")
    assert m_zp["progress_credit/n_elim_recovery_rows"] == 1.0, m_zp
    for i_r in (0, 1, 2, 3):
        got = _dec_mean(b_zp, tok, i_r)
        assert abs(got - 0.10) < 1e-6, (i_r, got)
    assert abs(_dec_mean(b_zp, tok, 4)) < 1e-6

    # 8e) Per-ASIN deduplication & per-trajectory cap (`elim_recovery_max_events=2`)
    rows_b1_cap = [
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s", "search[mens jeans]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b09nnmv9ln]", "response": _resp(m1, "d1", "click[b09nnmv9ln]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m2, "x1", "click[< prev]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b08disq002]", "response": _resp(mc_prev, "d2", "click[b08disq002]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_disq2, "executed_action": "click[< prev]", "response": _resp(m2, "x2", "click[< prev]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 5, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b09nnmv9ln]", "response": _resp(mc_prev, "d1 again", "click[b09nnmv9ln]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 6, "base_adv": 0.0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m2, "x1 again", "click[< prev]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 7, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b08disq003]", "response": _resp(mc_prev, "d3", "click[b08disq003]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 8, "base_adv": 0.0, "anchor_obs": obs_disq3, "executed_action": "click[< prev]", "response": _resp(m2, "x3", "click[< prev]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 9, "base_adv": 0.0, "anchor_obs": obs_res_multi, "executed_action": "click[b07gyww3ny]", "response": _resp(mc_prev, "good", "click[b07gyww3ny]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 10, "base_adv": 0.0, "anchor_obs": obs_true_item, "executed_action": "click[buy now]", "reward": 1.0, "response": _resp(m2, "buy", "click[buy now]")},
        {"uid": "g_b1c", "traj_uid": "b1c", "turn_idx": 11, "base_adv": 0.0, "anchor_obs": obs_done_win, "executed_action": "", "reward": 0.0, "response": _resp(m2, "done", "click[buy now]")},
    ]
    b_cap2 = _build_batch(tok, rows_b1_cap)
    m_cap2 = apply_progress_credit(b_cap2, tok, b1_cfg_on, env_name="Webshop")
    assert m_cap2["progress_credit/n_elim_recovery_rows"] == 2.0, m_cap2
    # Even with max_events=5, `b09nnmv9ln` leaving twice must NOT be credited twice (only d1, d2, d3 = 3)
    b_cap5 = _build_batch(tok, rows_b1_cap)
    m_cap5 = apply_progress_credit(b_cap5, tok, {**b1_cfg_on, "elim_recovery_max_events": 5}, env_name="Webshop")
    assert m_cap5["progress_credit/n_elim_recovery_rows"] == 3.0, m_cap5

    # 9) Full-spec `click[buy now]` in 0/8 scoring-bug all-fail group must NOT get spurious negative delta_prog,
    #    whereas premature `click[buy now]` (missing required option) MUST still receive negative delta_prog!
    rows_fs_buy = [
        {"uid": "g_fsb", "traj_uid": "fs1", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s", "search[mens jeans]")},
        {"uid": "g_fsb", "traj_uid": "fs1", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(m1, "open", "click[b07gyww3ny]")},
        {"uid": "g_fsb", "traj_uid": "fs1", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_true_item, "executed_action": "click[coal grey]", "response": _resp(m2, "opt1", "click[coal grey]")},
        {"uid": "g_fsb", "traj_uid": "fs1", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_true_item, "executed_action": "click[36w x 32l]", "response": _resp(m2, "opt2", "click[36w x 32l]")},
        {"uid": "g_fsb", "traj_uid": "fs1", "turn_idx": 4, "base_adv": 0.0, "anchor_obs": obs_true_item, "reward": 0.0, "ep_reward": 0.0, "executed_action": "click[buy now]", "response": _resp(m2, "full spec buy", "click[buy now]")},
    ]
    b_fs = _build_batch(tok, rows_fs_buy)
    m_fs = apply_progress_credit(b_fs, tok, b1_cfg_off, env_name="Webshop")
    assert m_fs["progress_credit/n_full_spec_buy_neg_masked"] == 1.0, m_fs
    assert abs(_dec_mean(b_fs, tok, 4)) < 1e-6, f"Full-spec buy now must not be negatively penalized: {_dec_mean(b_fs, tok, 4)}"

    rows_prem_buy = [
        {"uid": "g_pmb", "traj_uid": "pm1", "turn_idx": 0, "base_adv": 0.0, "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m0, "s", "search[mens jeans]")},
        {"uid": "g_pmb", "traj_uid": "pm1", "turn_idx": 1, "base_adv": 0.0, "anchor_obs": obs_res, "executed_action": "click[b07gyww3ny]", "response": _resp(m1, "open", "click[b07gyww3ny]")},
        {"uid": "g_pmb", "traj_uid": "pm1", "turn_idx": 2, "base_adv": 0.0, "anchor_obs": obs_true_item, "executed_action": "click[coal grey]", "response": _resp(m2, "opt1", "click[coal grey]")},
        {"uid": "g_pmb", "traj_uid": "pm1", "turn_idx": 3, "base_adv": 0.0, "anchor_obs": obs_true_item, "reward": 0.0, "ep_reward": 0.0, "executed_action": "click[buy now]", "response": _resp(m2, "premature buy missing size", "click[buy now]")},
    ]
    b_pm = _build_batch(tok, rows_prem_buy)
    m_pm = apply_progress_credit(b_pm, tok, b1_cfg_off, env_name="Webshop")
    assert m_pm["progress_credit/n_full_spec_buy_neg_masked"] == 0.0, m_pm
    assert _dec_mean(b_pm, tok, 3) < -0.5, f"Premature buy now missing required option must still get negative delta_prog: {_dec_mean(b_pm, tok, 3)}"

    # 10) Frozen Checked blind spot + clip-reversal counter on WebShop (logging-only: advantages unchanged!)
    m_ws_chk0 = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: none"
    m_ws_chk1 = "Status: target=jeans; item=none; selected=none\nEntities: none\nChecked: b09nnmv9ln"
    m_ws_item1 = "Status: target=jeans; item=b09nnmv9ln; selected=none\nEntities: none\nChecked: none"
    m_ws_item2 = "Status: target=jeans; item=b08disq002; selected=none\nEntities: none\nChecked: b09nnmv9ln"
    rows_ws_frozen = [
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 0, "base_adv": 0.0, "prev_memory": "", "prompt_text": f"Your task is to: {goal_ins}", "anchor_obs": obs_idx, "executed_action": "search[mens jeans]", "response": _resp(m_ws_chk0, "s", "search[mens jeans]")},
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 1, "base_adv": 0.0, "prev_memory": m_ws_chk0, "anchor_obs": obs_res_multi, "executed_action": "click[b09nnmv9ln]", "response": _resp(m_ws_chk0, "open d1", "click[b09nnmv9ln]")},
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 2, "base_adv": 0.0, "prev_memory": m_ws_chk0, "anchor_obs": obs_wrong_item, "executed_action": "click[< prev]", "response": _resp(m_ws_item1, "exit d1", "click[< prev]")},
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 3, "base_adv": 0.0, "prev_memory": m_ws_item1, "anchor_obs": obs_res_multi, "executed_action": "click[b08disq002]", "response": _resp(m_ws_chk1, "record d1", "click[b08disq002]")},
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 4, "base_adv": 0.0, "prev_memory": m_ws_chk1, "anchor_obs": obs_disq2, "executed_action": "click[< prev]", "response": _resp(m_ws_item2, "exit d2", "click[< prev]")},
        {"uid": "g_wf", "traj_uid": "wf", "turn_idx": 5, "base_adv": -0.4, "prev_memory": m_ws_item2, "anchor_obs": obs_res_multi, "executed_action": "click[b07gyww3ny]", "response": _resp(m_ws_chk1, "copy d1 only", "click[b07gyww3ny]")},
    ]
    b_wf = _build_batch(tok, rows_ws_frozen)
    m_wf = apply_fact_memory_credit(
        b_wf,
        tok,
        fc_cfg={"enable": True, "mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
        memory_schema="webshop_v3_1",
        env_name="Webshop",
    )
    assert m_wf["fact_credit/n_chk_append_opps"] == 0.0, m_wf
    assert "fact_credit/chk_co_retain_rate" not in m_wf, m_wf
    assert m_wf["fact_credit/n_chk_new_opps"] == 2.0, m_wf
    assert m_wf["fact_credit/n_chk_new_written"] == 1.0, m_wf
    assert m_wf["fact_credit/n_chk_missed_new"] == 1.0, m_wf
    assert abs(m_wf["fact_credit/chk_append_recall"] - 0.5) < 1e-6, m_wf
    assert m_wf["fact_credit/n_chk_freeze_opps"] == 1.0, m_wf
    assert m_wf["fact_credit/n_chk_frozen"] == 1.0, m_wf
    assert abs(m_wf["fact_credit/chk_freeze_rate"] - 1.0) < 1e-6, m_wf

    rows_ws_clip = [dict(r) for r in rows_ws_frozen]
    rows_ws_clip[3]["base_adv"] = 3.155
    b_wc = _build_batch(tok, rows_ws_clip)
    diag_wc: dict[str, torch.Tensor] = {}
    m_wc = apply_fact_memory_credit(
        b_wc,
        tok,
        fc_cfg={"enable": True, "mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
        memory_schema="webshop_v3_1",
        env_name="Webshop",
        diag_out=diag_wc,
    )
    assert m_wc["fact_credit/n_clip_rev_tokens"] > 0.0, m_wc
    assert m_wc["fact_credit/n_clip_rev_rows"] == 1.0, m_wc
    assert float(diag_wc["row_has_clip_rev"][3].item()) == 1.0, diag_wc
    assert float(diag_wc["row_delta_explicit"][3].item()) < 0.0, diag_wc
    assert float(diag_wc["row_delta_uncapped"][3].item()) > 0.0, diag_wc
    # Frozen cap=2.5 behavior unchanged on row 3
    l3 = int(b_wc.batch["response_mask"][3].sum().item())
    m3_span = find_memory_token_span(b_wc.batch["responses"][3, :l3].tolist(), tok)
    assert m3_span is not None
    assert abs(float(b_wc.batch["advantages"][3, m3_span[0] : m3_span[1]].min().item()) - 2.5) < 1e-6

    print("WebShop A_fact metrics:", fc_res)
    print("WebShop A_progress/F-RE metrics:", mp)
    print("WebShop All-Fail explore metrics:", m_af)
    print("ALL WEBSHOP V3.1 SCHEMA, ZERO-ORACLE K_T, ANTI-FARMING PHI & F-RE DUAL-CHANNEL UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
