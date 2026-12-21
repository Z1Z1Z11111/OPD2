#!/usr/bin/env python3
"""Real Qwen2.5-1.5B tokenizer unit tests for `apply_progress_credit` (`A_progress`) & 2-channel orthogonality."""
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

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.fact_credit import apply_fact_memory_credit, parse_structured_goal
from verl.trainer.ppo.mem_branch import find_memory_token_span
from verl.trainer.ppo.progress_credit import (
    apply_progress_credit,
    apply_token_shuffled_credit,
    apply_unsegmented_broadcast_credit,
    compute_goal_completion_potential,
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
        "traj_uid": np.array([r.get("traj_uid", f"traj_{i}") for r in rows], dtype=object),
        "turn_idx": np.array([int(r.get("turn_idx", 0)) for r in rows], dtype=np.int32),
        "anchor_obs": np.array([r.get("anchor_obs", "") for r in rows], dtype=object),
        "prev_memory": np.array([r.get("prev_memory", "") for r in rows], dtype=object),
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


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(CKPT_TOK), local_files_only=True)

    # 1) Pick2 4-stage progression + post-delivery retake penalty + anti-farming + backward search discount
    p_pick2 = "Your task is to: put two alarmclock in dresser."
    m0 = "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none"
    rows_g1 = [
        # Traj A (good): search (valid) -> invalid no-effect -> pick 1 -> deliver 1 -> pick distinct 2 -> deliver 2 (win)
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 0, "prompt_text": p_pick2, "anchor_obs": "You are in the middle of a room.", "response": _resp(m0, "go desk", "go to desk 1")},
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 1, "prompt_text": p_pick2, "anchor_obs": "On the desk 1, you see a alarmclock 1, and a alarmclock 2.", "is_no_effect": True, "response": _resp(m0, "noop", "open desk 1")},
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 2, "prompt_text": p_pick2, "anchor_obs": "Nothing happens.", "response": _resp(m0, "take 1", "take alarmclock 1 from desk 1")},
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 3, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 1 from the desk 1.", "response": _resp("Status: target=2 alarmclock -> dresser; holding=alarmclock 1\nEntities: alarmclock 2 [loc=desk 1]\nChecked: desk 1", "deliver 1", "move alarmclock 1 to dresser 1")},
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 4, "prompt_text": p_pick2, "anchor_obs": "You move the alarmclock 1 to the dresser 1.", "response": _resp("Status: target=2 alarmclock -> dresser; holding=none\nEntities: alarmclock 1 [loc=dresser 1, state=placed]; alarmclock 2 [loc=desk 1]\nChecked: desk 1, dresser 1", "take 2", "take alarmclock 2 from desk 1")},
        {"uid": "g_pick2", "traj_uid": "pA", "turn_idx": 5, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 2 from the desk 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp("Status: target=2 alarmclock -> dresser; holding=alarmclock 2\nEntities: alarmclock 1 [loc=dresser 1, state=placed]\nChecked: desk 1, dresser 1", "deliver 2", "move alarmclock 2 to dresser 1")},
        # Traj B (retake & re-deliver farming attempt): pick 1 -> deliver 1 -> RETAKE 1 -> RE-DELIVER 1 -> RETAKE 1
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 0, "prompt_text": p_pick2, "anchor_obs": "On the desk 1, you see a alarmclock 1.", "response": _resp(m0, "take 1", "take alarmclock 1 from desk 1")},
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 1, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 1 from the desk 1.", "response": _resp(m0, "deliver 1", "move alarmclock 1 to dresser 1")},
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 2, "prompt_text": p_pick2, "anchor_obs": "You move the alarmclock 1 to the dresser 1.", "response": _resp(m0, "mistake retake 1", "take alarmclock 1 from dresser 1")},
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 3, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 1 from the dresser 1.", "response": _resp(m0, "re-deliver 1 farm attempt", "move alarmclock 1 to dresser 1")},
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 4, "prompt_text": p_pick2, "anchor_obs": "You move the alarmclock 1 to the dresser 1.", "response": _resp(m0, "retake 1 again", "take alarmclock 1 from dresser 1")},
        {"uid": "g_pick2", "traj_uid": "pB", "turn_idx": 5, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 1 from the dresser 1.", "response": _resp(m0, "noop", "look")},
        # Padding adjust copy row
        {"uid": "g_pick2", "traj_uid": "pCopy", "turn_idx": 0, "is_adjust_copy": True, "base_adv": 0.0, "prompt_text": p_pick2, "anchor_obs": "You pick up the alarmclock 1 from the desk 1.", "response": _resp(m0, "copy", "look")},
    ]
    b1 = _build_batch(tok, rows_g1)
    m1 = apply_progress_credit(b1, tok, {"lambda_prog": 0.5, "gamma": 0.85, "regression_weight": 1.0})
    assert m1["progress_credit/mem_adv_max_diff"] == 0.0, m1
    # Valid search step 0 gets discounted positive credit; no-effect step 1 gets less than step 0 (0 raw -> negative centered)
    assert _dec_mean(b1, tok, 0) > _dec_mean(b1, tok, 1), (_dec_mean(b1, tok, 0), _dec_mean(b1, tok, 1))
    # Distinct 2nd pickup (row 4) >> erroneous retake of 1st item (row 8)
    assert _dec_mean(b1, tok, 4) > 0.25, _dec_mean(b1, tok, 4)
    assert _dec_mean(b1, tok, 8) < -0.45, _dec_mean(b1, tok, 8)
    # Re-delivering already high-water-marked item (row 9) gets ZERO raw milestone advance (strictly <= no-effect baseline row 1!)
    assert abs(_dec_mean(b1, tok, 9) - _dec_mean(b1, tok, 1)) < 1e-6, (_dec_mean(b1, tok, 9), _dec_mean(b1, tok, 1))
    # Copy row untouched
    assert float(b1.batch["advantages"][12].abs().max().item()) == 0.0

    # 2) Anti-idle-bonus test: group where oscillation makes mean(u) < 0 must NOT give positive credit to u=0 idle steps
    p_s = "Your task is to: put a apple in fridge."
    ms = "Status: target=apple -> fridge; holding=none\nEntities: none\nChecked: none"
    rows_idle = [
        # Oscillating trajectory: pick (+0.5) -> drop wrong (-0.5) -> re-pick (0 hwm!) -> drop wrong (-0.5) => net sum = -0.5 < 0!
        {"uid": "g_neg", "traj_uid": "osc", "turn_idx": 0, "prompt_text": p_s, "anchor_obs": "On counter 1, you see a apple 1.", "response": _resp(ms, "t", "take apple 1 from counter 1")},
        {"uid": "g_neg", "traj_uid": "osc", "turn_idx": 1, "prompt_text": p_s, "anchor_obs": "You pick up the apple 1 from the counter 1.", "response": _resp(ms, "drop wrong", "move apple 1 to table 1")},
        {"uid": "g_neg", "traj_uid": "osc", "turn_idx": 2, "prompt_text": p_s, "anchor_obs": "You move the apple 1 to the table 1.", "response": _resp(ms, "repick", "take apple 1 from table 1")},
        {"uid": "g_neg", "traj_uid": "osc", "turn_idx": 3, "prompt_text": p_s, "anchor_obs": "You pick up the apple 1 from the table 1.", "response": _resp(ms, "drop wrong 2", "move apple 1 to table 1")},
        {"uid": "g_neg", "traj_uid": "osc", "turn_idx": 4, "prompt_text": p_s, "anchor_obs": "You move the apple 1 to the table 1.", "response": _resp(ms, "idle", "look")},
        # Pure idle clutter sibling
        {"uid": "g_neg", "traj_uid": "idle", "turn_idx": 0, "prompt_text": p_s, "anchor_obs": "Nothing happens.", "response": _resp(ms, "idle", "take potato 1 from counter 1")},
        {"uid": "g_neg", "traj_uid": "idle", "turn_idx": 1, "prompt_text": p_s, "anchor_obs": "You pick up the potato 1 from the counter 1.", "response": _resp(ms, "idle", "look")},
    ]
    b_idle = _build_batch(tok, rows_idle)
    apply_progress_credit(b_idle, tok, {"lambda_prog": 0.5})
    assert _dec_mean(b_idle, tok, 5) == 0.0, f"Clutter/idle row received artificial bonus: {_dec_mean(b_idle, tok, 5)}"
    assert _dec_mean(b_idle, tok, 0) > 0.2, _dec_mean(b_idle, tok, 0)
    assert _dec_mean(b_idle, tok, 1) < -0.2, _dec_mean(b_idle, tok, 1)

    # 3) Look task: `take desklamp 1` (0 progress) vs `take cd 1` (+0.5) -> `use desklamp 1` (+0.5 win)
    p_look = "Your task is to: examine the cd with the desklamp."
    ml = "Status: target=examine cd with desklamp; holding=none\nEntities: none\nChecked: none"
    rows_look = [
        {"uid": "g_look", "traj_uid": "l_good", "turn_idx": 0, "prompt_text": p_look, "anchor_obs": "On desk 1, you see a cd 1, and a desklamp 1.", "response": _resp(ml, "take cd", "take cd 1 from desk 1")},
        {"uid": "g_look", "traj_uid": "l_good", "turn_idx": 1, "prompt_text": p_look, "anchor_obs": "You pick up the cd 1 from the desk 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(ml, "use lamp", "use desklamp 1")},
        {"uid": "g_look", "traj_uid": "l_bad", "turn_idx": 0, "prompt_text": p_look, "anchor_obs": "On desk 1, you see a cd 1, and a desklamp 1.", "response": _resp(ml, "take lamp mistake", "take desklamp 1 from desk 1")},
        {"uid": "g_look", "traj_uid": "l_bad", "turn_idx": 1, "prompt_text": p_look, "anchor_obs": "You pick up the desklamp 1 from the desk 1.", "response": _resp(ml, "stuck", "look")},
    ]
    b_look = _build_batch(tok, rows_look)
    apply_progress_credit(b_look, tok, {"lambda_prog": 0.5})
    assert _dec_mean(b_look, tok, 0) > 0.25 and _dec_mean(b_look, tok, 1) > 0.25
    assert _dec_mean(b_look, tok, 2) < -0.25, f"Taking desklamp should be penalized relative to cd: {_dec_mean(b_look, tok, 2)}"

    # 4) Cool task + non-target `heat potato 2` loop + exact 2-channel orthogonality with `apply_fact_memory_credit`
    p_cool = "Your task is to: cool some pan and put it in countertop."
    mc0 = "Status: target=cool pan -> countertop; holding=none\nEntities: none\nChecked: none"
    mc1 = "Status: target=cool pan -> countertop; holding=pan 1\nEntities: none\nChecked: stoveburner 1"
    mc2 = "Status: target=cool pan -> countertop; holding=cool pan 1\nEntities: none\nChecked: stoveburner 1, fridge 1"
    rows_cool = [
        {"uid": "g_cool", "traj_uid": "c_good", "turn_idx": 0, "base_adv": 0.2, "prev_memory": "", "prompt_text": p_cool, "anchor_obs": "On stoveburner 1, you see a pan 1.", "response": _resp(mc0, "pick pan", "take pan 1 from stoveburner 1")},
        {"uid": "g_cool", "traj_uid": "c_good", "turn_idx": 1, "base_adv": 0.2, "prev_memory": mc0, "prompt_text": p_cool, "anchor_obs": "You pick up the pan 1 from the stoveburner 1.", "response": _resp(mc1, "cool pan", "cool pan 1 with fridge 1")},
        {"uid": "g_cool", "traj_uid": "c_good", "turn_idx": 2, "base_adv": 0.2, "prev_memory": mc1, "prompt_text": p_cool, "anchor_obs": "You cool the pan 1 using the fridge 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(mc2, "deliver pan", "move pan 1 to countertop 1")},
        {"uid": "g_cool", "traj_uid": "c_bad", "turn_idx": 0, "base_adv": -0.2, "prev_memory": "", "prompt_text": p_cool, "anchor_obs": "In microwave 1, you see a potato 2.", "response": _resp(mc0, "pick potato", "take potato 2 from microwave 1")},
        {"uid": "g_cool", "traj_uid": "c_bad", "turn_idx": 1, "base_adv": -0.2, "prev_memory": mc0, "prompt_text": p_cool, "anchor_obs": "You pick up the potato 2 from the microwave 1.", "response": _resp("Status: target=cool pan -> countertop; holding=potato 2\nEntities: none\nChecked: microwave 1", "heat potato loop", "heat potato 2 with microwave 1")},
        {"uid": "g_cool", "traj_uid": "c_bad", "turn_idx": 2, "base_adv": -0.2, "prev_memory": "Status: target=cool pan -> countertop; holding=potato 2\nEntities: none\nChecked: microwave 1", "prompt_text": p_cool, "anchor_obs": "You heat the potato 2 using the microwave 1.", "response": _resp("Status: target=cool pan -> countertop; holding=hot potato 2\nEntities: none\nChecked: microwave 1", "heat potato again", "heat potato 2 with microwave 1")},
    ]
    b_fact_only = _build_batch(tok, rows_cool)
    b_prog_only = _build_batch(tok, rows_cool)
    b_both = _build_batch(tok, rows_cool)

    fc_cfg = {"enable": True, "mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5}
    pc_cfg = {"enable": True, "lambda_prog": 0.5, "gamma": 0.85, "regression_weight": 1.0}

    m_fo = apply_fact_memory_credit(b_fact_only, tok, fc_cfg=fc_cfg)
    m_po = apply_progress_credit(b_prog_only, tok, prog_cfg=pc_cfg)
    m_b_f = apply_fact_memory_credit(b_both, tok, fc_cfg=fc_cfg)
    m_b_p = apply_progress_credit(b_both, tok, prog_cfg=pc_cfg)

    assert m_fo["fact_credit/act_adv_max_diff"] == 0.0
    assert m_po["progress_credit/mem_adv_max_diff"] == 0.0
    assert m_b_f["fact_credit/act_adv_max_diff"] == 0.0
    assert m_b_p["progress_credit/mem_adv_max_diff"] == 0.0

    for i in range(len(rows_cool)):
        L = int(b_both.batch["response_mask"][i].sum().item())
        ids = b_both.batch["responses"][i, :L].tolist()
        _, e_idx = find_memory_token_span(ids, tok)
        mem_diff = float((b_both.batch["advantages"][i, :e_idx] - b_fact_only.batch["advantages"][i, :e_idx]).abs().max().item())
        dec_diff = float((b_both.batch["advantages"][i, e_idx:L] - b_prog_only.batch["advantages"][i, e_idx:L]).abs().max().item())
        assert mem_diff == 0.0, f"Row {i} memory channel leaked: {mem_diff}"
        assert dec_diff == 0.0, f"Row {i} decision channel leaked: {dec_diff}"

    # Verify `heat potato 2` gets penalized on `<think><action>` relative to `cool pan 1`
    assert _dec_mean(b_both, tok, 1) > 0.45, _dec_mean(b_both, tok, 1)
    assert _dec_mean(b_both, tok, 4) < -0.35, _dec_mean(b_both, tok, 4)
    assert m_b_p["progress_credit/aux_to_grpo_abs_ratio"] > 0.0, m_b_p

    # 5) Exact `case_0004` cross-receptacle Pick2 regression:
    #    cd 1 -> drawer 1 (Phi=0.50), take cd 2 (Phi=0.75), move cd 2 -> drawer 2 (NOT won! Phi=0.50, negative regression!),
    #    take cd 2 from drawer 2 (Phi=0.75, NOT penalized!), move cd 2 -> drawer 1 (won! Phi=1.00, positive HWM advance!)
    p_cd = "Your task is to: put two cd in drawer."
    mcd = "Status: target=2 cd -> drawer; holding=none\nEntities: none\nChecked: none"
    gs_cd = parse_structured_goal(p_cd)

    # Check exact potential values first across all non-winning stages (strict < 1.0 cap!)
    k_cross = {
        "holding": "none",
        "obj_loc": {"cd 1": "drawer 1", "cd 2": "drawer 2"},
        "obj_states": {},
        "delivered_objs": {"cd 1", "cd 2"},
    }
    phi_cross = compute_goal_completion_potential(k_cross, gs_cd, p_cd, step_won=False)
    assert abs(phi_cross - 0.50) < 1e-6, f"Cross-receptacle Pick2 must be 0.50, got {phi_cross}"
    phi_same_not_won = compute_goal_completion_potential(
        {"holding": "none", "obj_loc": {"cd 1": "drawer 1", "cd 2": "drawer 1"}, "obj_states": {}, "delivered_objs": {"cd 1", "cd 2"}},
        gs_cd,
        p_cd,
        step_won=False,
    )
    assert phi_same_not_won < 1.0, f"Non-winning Pick2 must stay < 1.0, got {phi_same_not_won}"
    assert compute_goal_completion_potential({"holding": "apple 1", "obj_loc": {"apple 1": "fridge 1"}, "obj_states": {}, "delivered_objs": {"apple 1"}}, parse_structured_goal("put a apple in fridge."), "put a apple in fridge.", step_won=False) < 1.0
    assert compute_goal_completion_potential({"holding": "none", "obj_loc": {"pan 1": "countertop 1"}, "obj_states": {"pan 1": {"cool"}}, "delivered_objs": {"pan 1"}}, parse_structured_goal("cool some pan and put it in countertop."), "cool some pan and put it in countertop.", step_won=False) < 1.0

    rows_c0004 = [
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 0, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "On the desk 1, you see a cd 1, and a cd 2.", "response": _resp(mcd, "t1", "take cd 1 from desk 1")},
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 1, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "You pick up the cd 1 from the desk 1.", "response": _resp(mcd, "m1", "move cd 1 to drawer 1")},
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 2, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "You move the cd 1 to the drawer 1.", "response": _resp(mcd, "t2", "take cd 2 from desk 1")},
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 3, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "You pick up the cd 2 from the desk 1.", "response": _resp(mcd, "wrong drawer 2", "move cd 2 to drawer 2")},
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 4, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "You move the cd 2 to the drawer 2.", "response": _resp(mcd, "fix retake cd 2", "take cd 2 from drawer 2")},
        {"uid": "g_c0004", "traj_uid": "c4", "turn_idx": 5, "base_adv": 0.3, "prompt_text": p_cd, "anchor_obs": "You pick up the cd 2 from the drawer 2.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(mcd, "deliver right drawer 1", "move cd 2 to drawer 1")},
    ]
    b_c4 = _build_batch(tok, rows_c0004)
    m_c4 = apply_progress_credit(b_c4, tok, {"lambda_prog": 0.5, "gamma": 0.85, "regression_weight": 1.0})
    assert m_c4["progress_credit/n_regressions"] == 1.0, m_c4  # ONLY wrong `drawer 2`, NOT corrective `take cd 2 from drawer 2`!
    assert _dec_mean(b_c4, tok, 3) < 0.0, f"Wrong-receptacle move cd 2 -> drawer 2 must be penalized (<0.3 base): {_dec_mean(b_c4, tok, 3)}"
    assert _dec_mean(b_c4, tok, 4) > _dec_mean(b_c4, tok, 3), (_dec_mean(b_c4, tok, 4), _dec_mean(b_c4, tok, 3))
    assert _dec_mean(b_c4, tok, 5) > 0.45, f"Final winning same-receptacle delivery should gain HWM milestone advance: {_dec_mean(b_c4, tok, 5)}"
    assert m_c4["progress_credit/aux_to_grpo_abs_ratio"] > 0.0, m_c4

    # 6) Unclosed <memory> boundary isolation: skip A_progress on malformed row, preserve pure GRPO, keep mem_adv_max_diff == 0.0
    p_unclosed = "Your task is to: put a apple in fridge."
    mu = "Status: target=apple -> fridge; holding=none\nEntities: none\nChecked: none"
    bad_unclosed_resp = "<memory>\nStatus: target=apple -> fridge; holding=none\n<think>pick</think>\n<action>take apple 1 from table 1</action>"
    rows_unclosed = [
        {"uid": "g_unclosed", "traj_uid": "u_bad", "turn_idx": 0, "base_adv": -0.5, "prompt_text": p_unclosed, "anchor_obs": "On table 1, you see a apple 1.", "response": bad_unclosed_resp},
        {"uid": "g_unclosed", "traj_uid": "u_bad", "turn_idx": 1, "base_adv": -0.5, "prompt_text": p_unclosed, "anchor_obs": "You pick up the apple 1 from the table 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(mu, "put", "move apple 1 to fridge 1")},
        {"uid": "g_unclosed", "traj_uid": "u_good", "turn_idx": 0, "base_adv": 0.2, "prompt_text": p_unclosed, "anchor_obs": "On table 1, you see a apple 1.", "response": _resp(mu, "pick", "take apple 1 from table 1")},
        {"uid": "g_unclosed", "traj_uid": "u_good", "turn_idx": 1, "base_adv": 0.2, "prompt_text": p_unclosed, "anchor_obs": "You pick up the apple 1 from the table 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(mu, "put", "move apple 1 to fridge 1")},
        {"uid": "g_unclosed", "traj_uid": "u_idle", "turn_idx": 0, "base_adv": 0.0, "prompt_text": p_unclosed, "anchor_obs": "Nothing happens.", "response": _resp(mu, "idle", "look")},
    ]
    b_unclosed = _build_batch(tok, rows_unclosed)
    m_unclosed = apply_progress_credit(b_unclosed, tok, {"lambda_prog": 0.5})
    assert m_unclosed["progress_credit/n_unclosed_mem_skipped"] == 1.0, m_unclosed
    assert m_unclosed["progress_credit/mem_adv_max_diff"] == 0.0, m_unclosed
    l0 = int(b_unclosed.batch["response_mask"][0].sum().item())
    assert torch.allclose(b_unclosed.batch["advantages"][0, :l0], torch.full((l0,), -0.5)), b_unclosed.batch["advantages"][0, :l0]
    assert _dec_mean(b_unclosed, tok, 2) > 0.2, _dec_mean(b_unclosed, tok, 2)

    # 7) Per-instance transform potential: unheated apple 2 must NOT inherit heated state of apple 1
    p_heat = "Your task is to: heat some apple and put it in countertop."
    g_heat = parse_structured_goal(p_heat)
    req_tr = str(g_heat.get("req_tr", "") or "")
    assert req_tr, g_heat
    phi_pick1 = compute_goal_completion_potential({"holding": "apple 1", "obj_states": {}}, g_heat, p_heat, False)
    phi_heat1 = compute_goal_completion_potential({"holding": "apple 1", "obj_states": {"apple 1": {req_tr}}}, g_heat, p_heat, False)
    phi_drop1 = compute_goal_completion_potential({"holding": "none", "obj_states": {"apple 1": {req_tr}}}, g_heat, p_heat, False)
    phi_pick2_unheated = compute_goal_completion_potential({"holding": "apple 2", "obj_states": {"apple 1": {req_tr}}}, g_heat, p_heat, False)
    assert abs(phi_pick1 - 1.0 / 3.0) < 1e-6, phi_pick1
    assert abs(phi_heat1 - 2.0 / 3.0) < 1e-6, phi_heat1
    assert abs(phi_drop1 - 0.0) < 1e-6, phi_drop1
    assert abs(phi_pick2_unheated - 1.0 / 3.0) < 1e-6, phi_pick2_unheated

    # 8) compute_grpo_outcome_advantage returns independent (non-aliased) advantages & returns tensors
    tlr = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    rmask = torch.ones((2, 3), dtype=torch.float32)
    idx_arr = np.array(["g_alias", "g_alias"], dtype=object)
    traj_arr = np.array(["t0", "t1"], dtype=object)
    grpo_adv, grpo_ret = compute_grpo_outcome_advantage(
        token_level_rewards=tlr, response_mask=rmask, index=idx_arr, traj_index=traj_arr
    )
    assert grpo_adv.data_ptr() != grpo_ret.data_ptr(), (grpo_adv.data_ptr(), grpo_ret.data_ptr())
    grpo_ret_orig = grpo_ret.clone()
    grpo_adv.add_(5.0)
    assert torch.allclose(grpo_ret, grpo_ret_orig), (grpo_ret, grpo_ret_orig)

    # 9) Auxiliary-only clipping: large GRPO base advantages (+/-5.0) must never be reverse-weakened by max_abs_adv
    p_clip = "Your task is to: put a apple in fridge."
    m_clip_str = "Status: target=apple -> fridge; holding=none\nEntities: none\nChecked: none"
    rows_clip = [
        {"uid": "g_clip", "traj_uid": "c_pos", "turn_idx": 0, "base_adv": 5.0, "prompt_text": p_clip, "anchor_obs": "On table 1, you see a apple 1.", "response": _resp(m_clip_str, "pick", "take apple 1 from table 1")},
        {"uid": "g_clip", "traj_uid": "c_pos", "turn_idx": 1, "base_adv": 0.0, "prompt_text": p_clip, "anchor_obs": "You pick up the apple 1 from the table 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(m_clip_str, "put", "move apple 1 to fridge 1")},
        {"uid": "g_clip", "traj_uid": "c_neg", "turn_idx": 0, "base_adv": 0.0, "prompt_text": p_clip, "anchor_obs": "On table 1, you see a apple 1.", "response": _resp(m_clip_str, "pick", "take apple 1 from table 1")},
        {"uid": "g_clip", "traj_uid": "c_neg", "turn_idx": 1, "base_adv": -5.0, "prompt_text": p_clip, "anchor_obs": "You pick up the apple 1 from the table 1.", "response": _resp(m_clip_str, "drop wrong", "move apple 1 to table 1")},
        {"uid": "g_clip", "traj_uid": "c_neg", "turn_idx": 2, "base_adv": 0.0, "prompt_text": p_clip, "anchor_obs": "You move the apple 1 to the table 1.", "response": _resp(m_clip_str, "idle", "look")},
    ]
    b_clip = _build_batch(tok, rows_clip)
    m_clip = apply_progress_credit(b_clip, tok, {"lambda_prog": 0.5, "max_abs_adv": 3.0})
    assert m_clip["progress_credit/mem_adv_max_diff"] == 0.0, m_clip
    assert _dec_mean(b_clip, tok, 0) > 5.2, f"Positive base_adv (+5.0) was weakened/clamped: {_dec_mean(b_clip, tok, 0)}"
    assert _dec_mean(b_clip, tok, 3) < -5.2, f"Negative base_adv (-5.0) was weakened/clamped: {_dec_mean(b_clip, tok, 3)}"

    b_clip_big = _build_batch(tok, rows_clip)
    m_clip_big = apply_progress_credit(b_clip_big, tok, {"lambda_prog": 10.0, "max_abs_adv": 3.0})
    assert m_clip_big["progress_credit/mem_adv_max_diff"] == 0.0, m_clip_big
    dm_big = _dec_mean(b_clip_big, tok, 0)
    assert 5.0 < dm_big <= 8.0 + 1e-5, f"Auxiliary delta should be capped at +3.0 on top of +5.0 base: {dm_big}"

    # 10) Arm G (unsegmented_broadcast): exact per-row signed budget match with Arm F + uniform shift + sign-conflict metrics
    p_g = "Your task is to: put a apple in fridge."
    mg0 = "Status: target=apple -> fridge; holding=none\nEntities: none\nChecked: none"
    mg1 = "Status: target=apple -> fridge; holding=apple 1\nEntities: none\nChecked: table 1"
    mg2 = "Status: target=apple -> fridge; holding=none\nEntities: apple 1 [loc=table 1]\nChecked: table 1"
    rows_g_vs_f = [
        {"uid": "g_fg", "traj_uid": "fg_good", "turn_idx": 0, "base_adv": 0.3, "prev_memory": "", "prompt_text": p_g, "anchor_obs": "On table 1, you see a apple 1.", "response": _resp(mg0, "pick", "take apple 1 from table 1")},
        {"uid": "g_fg", "traj_uid": "fg_good", "turn_idx": 1, "base_adv": 0.3, "prev_memory": mg0, "prompt_text": p_g, "anchor_obs": "You pick up the apple 1 from the table 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(mg1, "deliver", "move apple 1 to fridge 1")},
        {"uid": "g_fg", "traj_uid": "fg_conf", "turn_idx": 0, "base_adv": -0.2, "prev_memory": "", "prompt_text": p_g, "anchor_obs": "On table 1, you see a apple 1.", "response": _resp(mg0, "pick", "take apple 1 from table 1")},
        {"uid": "g_fg", "traj_uid": "fg_conf", "turn_idx": 1, "base_adv": -0.2, "prev_memory": mg0, "prompt_text": p_g, "anchor_obs": "You pick up the apple 1 from the table 1.", "response": _resp(mg1, "drop wrong", "move apple 1 to table 1")},
        {"uid": "g_fg", "traj_uid": "fg_conf", "turn_idx": 2, "base_adv": -0.2, "prev_memory": mg1, "prompt_text": p_g, "anchor_obs": "You move the apple 1 to the table 1.", "response": _resp(mg2, "idle", "look")},
        {"uid": "g_fg", "traj_uid": "fg_copy", "turn_idx": 0, "is_adjust_copy": True, "base_adv": 0.0, "prev_memory": "", "prompt_text": p_g, "anchor_obs": "Nothing happens.", "response": _resp(mg0, "copy", "look")},
    ]
    b_seg = _build_batch(tok, rows_g_vs_f)
    b_unseg = _build_batch(tok, rows_g_vs_f)
    orig_g = b_unseg.batch["advantages"].clone()

    fc_fg = {"enable": True, "mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5}
    pc_fg = {"enable": True, "lambda_prog": 0.5, "gamma": 0.85, "regression_weight": 1.0, "max_abs_adv": 3.0}

    m_f_fact = apply_fact_memory_credit(b_seg, tok, fc_cfg=fc_fg, memory_schema="v3_1")
    m_f_prog = apply_progress_credit(b_seg, tok, prog_cfg=pc_fg)
    m_g = apply_unsegmented_broadcast_credit(b_unseg, tok, fc_cfg=fc_fg, prog_cfg=pc_fg, memory_schema="v3_1")

    assert m_f_fact["fact_credit/act_adv_max_diff"] == 0.0
    assert m_f_prog["progress_credit/mem_adv_max_diff"] == 0.0
    assert m_g["unseg_broadcast/budget_max_err"] < 1e-5, m_g
    assert m_g["unseg_broadcast/n_sign_conflict_rows"] >= 1.0, m_g
    assert m_g["unseg_broadcast/cancel_ratio"] > 0.0, m_g

    for i in range(len(rows_g_vs_f) - 1):
        valid_i = b_unseg.batch["response_mask"][i] > 0
        sum_seg = float((b_seg.batch["advantages"][i, valid_i] - orig_g[i, valid_i]).sum().item())
        sum_unseg = float((b_unseg.batch["advantages"][i, valid_i] - orig_g[i, valid_i]).sum().item())
        assert abs(sum_unseg - sum_seg) < 1e-4, (i, sum_unseg, sum_seg)
        shifts = b_unseg.batch["advantages"][i, valid_i] - orig_g[i, valid_i]
        assert float(shifts.std(unbiased=False).item()) < 1e-6, (i, shifts)
    assert float(b_unseg.batch["advantages"][5].abs().max().item()) == 0.0

    # 10b) Arm H-RE token_shuffle: exact multiset conservation (0% L1 cancellation, identical pos/neg/zero counts, relocated across spans)
    b_shuf = _build_batch(tok, rows_g_vs_f)
    m_shuf = apply_token_shuffled_credit(
        b_shuf,
        tok,
        fc_cfg=fc_fg,
        prog_cfg=pc_fg,
        memory_schema="v3_1",
        shuffle_seed=20261219,
        step_idx=7,
    )
    assert m_shuf["token_shuffle/multiset_max_err"] < 1e-6, m_shuf
    assert m_shuf["token_shuffle/n_sign_conflict_rows"] == m_g["unseg_broadcast/n_sign_conflict_rows"], (m_shuf, m_g)
    assert m_shuf["token_shuffle/token_changed_frac"] > 0.15, m_shuf
    total_seg_l1 = 0.0
    total_unseg_l1 = 0.0
    total_shuf_l1 = 0.0
    any_relocated = False
    for i in range(len(rows_g_vs_f) - 1):
        valid_i = b_shuf.batch["response_mask"][i] > 0
        aux_seg_i = b_seg.batch["advantages"][i, valid_i] - orig_g[i, valid_i]
        aux_unseg_i = b_unseg.batch["advantages"][i, valid_i] - orig_g[i, valid_i]
        aux_shuf_i = b_shuf.batch["advantages"][i, valid_i] - orig_g[i, valid_i]
        # Exact multiset equality with segmented F-RE on every row
        assert float((torch.sort(aux_shuf_i).values - torch.sort(aux_seg_i).values).abs().max().item()) < 1e-6
        # Padding tokens untouched
        assert float((b_shuf.batch["advantages"][i, ~valid_i] - orig_g[i, ~valid_i]).abs().max().item()) == 0.0
        if float((aux_shuf_i - aux_seg_i).abs().max().item()) > 1e-5:
            any_relocated = True
        total_seg_l1 += float(aux_seg_i.abs().sum().item())
        total_unseg_l1 += float(aux_unseg_i.abs().sum().item())
        total_shuf_l1 += float(aux_shuf_i.abs().sum().item())
    assert any_relocated, "token_shuffle failed to relocate auxiliary advantages across tokens!"
    assert abs(total_shuf_l1 - total_seg_l1) < 1e-4, (total_shuf_l1, total_seg_l1)
    assert total_shuf_l1 > total_unseg_l1 + 1e-3, (total_shuf_l1, total_unseg_l1)
    # Copy row untouched
    assert float(b_shuf.batch["advantages"][5].abs().max().item()) == 0.0

    # 11) F-RE Test 1: Default-off bit-for-bit backward compatibility
    p_fre_cool = "Your task is to: cool some pan and put it in table."
    m_fre_none = "Status: target=pan -> table; holding=none\nEntities: none\nChecked: none"
    rows_compat = [
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 0, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "check c1", "go to countertop 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 1, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "revisit c1", "go to countertop 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 2, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "check s1", "go to stoveburner 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 3, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "On the stoveburner 1, you see a pan 1.", "response": _resp(m_fre_none, "take", "take pan 1 from stoveburner 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 4, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "You pick up the pan 1 from the stoveburner 1.", "response": _resp(m_fre_none, "cool", "cool pan 1 with fridge 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_win", "turn_idx": 5, "base_adv": 0.6, "prompt_text": p_fre_cool, "anchor_obs": "You cool the pan 1 using the fridge 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(m_fre_none, "put", "move pan 1 to table 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_fail", "turn_idx": 0, "base_adv": -0.6, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "check d1", "go to diningtable 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_fail", "turn_idx": 1, "base_adv": -0.6, "prompt_text": p_fre_cool, "anchor_obs": "On the diningtable 1, you see nothing.", "response": _resp(m_fre_none, "revisit d1", "go to diningtable 1")},
        {"uid": "g_fre_cmp", "traj_uid": "cmp_fail", "turn_idx": 2, "base_adv": -0.6, "prompt_text": p_fre_cool, "anchor_obs": "On the diningtable 1, you see nothing.", "response": _resp(m_fre_none, "idle", "look")},
    ]
    b_cmp_a = _build_batch(tok, rows_compat)
    b_cmp_b = _build_batch(tok, rows_compat)
    m_cmp_a = apply_progress_credit(b_cmp_a, tok, {"lambda_prog": 0.5})
    m_cmp_b = apply_progress_credit(
        b_cmp_b,
        tok,
        {
            "lambda_prog": 0.5,
            "mask_empty_revisit_pos_prog": False,
            "explore_enable": False,
            "explore_lambda": 0.10,
            "explore_max_novel_steps": 10,
        },
    )
    assert float((b_cmp_a.batch["advantages"] - b_cmp_b.batch["advantages"]).abs().max().item()) == 0.0
    assert m_cmp_b["progress_credit/n_revisit_pos_masked"] == 0.0, m_cmp_b
    assert m_cmp_b["progress_credit/n_explore_bonus_rows"] == 0.0, m_cmp_b

    # 12) F-RE Test 2: Aimless empty-revisit masking on winning traj (post-normalization, zero explore bonus on win)
    rows_rev = [
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 0, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "c1", "go to countertop 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 1, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "sh1", "go to shelf 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 2, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "On the shelf 1, you see nothing.", "response": _resp(m_fre_none, "rev c1", "go to countertop 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 3, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "sb1", "go to stoveburner 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 4, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "On the stoveburner 1, you see a pan 1.", "response": _resp(m_fre_none, "take", "take pan 1 from stoveburner 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 5, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "You pick up the pan 1 from the stoveburner 1.", "response": _resp(m_fre_none, "cool", "cool pan 1 with fridge 1")},
        {"uid": "g_rev", "traj_uid": "rev_win", "turn_idx": 6, "base_adv": 0.5, "prompt_text": p_fre_cool, "anchor_obs": "You cool the pan 1 using the fridge 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(m_fre_none, "put", "move pan 1 to table 1")},
        {"uid": "g_rev", "traj_uid": "rev_fail", "turn_idx": 0, "base_adv": -0.5, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "look", "look")},
        {"uid": "g_rev", "traj_uid": "rev_fail", "turn_idx": 1, "base_adv": -0.5, "prompt_text": p_fre_cool, "anchor_obs": "Nothing happens.", "response": _resp(m_fre_none, "idle", "look")},
    ]
    b_rev_nomask = _build_batch(tok, rows_rev)
    b_rev_mask = _build_batch(tok, rows_rev)
    m_rev_nomask = apply_progress_credit(b_rev_nomask, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": False, "explore_enable": True, "explore_lambda": 0.10})
    m_rev_mask = apply_progress_credit(b_rev_mask, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10})
    assert m_rev_mask["progress_credit/mem_adv_max_diff"] == 0.0, m_rev_mask
    assert m_rev_mask["progress_credit/n_revisit_pos_masked"] >= 1.0, m_rev_mask
    assert _dec_mean(b_rev_nomask, tok, 2) > 0.5 + 1e-4, _dec_mean(b_rev_nomask, tok, 2)
    assert abs(_dec_mean(b_rev_mask, tok, 2) - 0.5) < 1e-6, f"Aimless revisit not clamped to base_adv: {_dec_mean(b_rev_mask, tok, 2)}"
    assert abs(_dec_mean(b_rev_mask, tok, 1) - _dec_mean(b_rev_nomask, tok, 1)) < 1e-6, "Valid search step (shelf 1) changed!"
    assert abs(_dec_mean(b_rev_mask, tok, 3) - _dec_mean(b_rev_nomask, tok, 3)) < 1e-6, "Valid search step (stoveburner 1) changed!"
    assert m_rev_nomask["progress_credit/n_explore_bonus_rows"] == 0.0, m_rev_nomask
    assert m_rev_mask["progress_credit/n_explore_bonus_rows"] == 0.0, m_rev_mask

    # 13) F-RE Test 3: Purposeful return guard (Cool task returning to checked-empty fridge 1 and destination countertop 1)
    p_purp = "Your task is to: cool some pan and put it in countertop."
    m_purp = "Status: target=pan -> countertop; holding=none\nEntities: none\nChecked: none"
    rows_purp = [
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 0, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_purp, "f1", "go to fridge 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 1, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "On the fridge 1, you see nothing.", "response": _resp(m_purp, "c1", "go to countertop 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 2, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_purp, "sb1", "go to stoveburner 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 3, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "On the stoveburner 1, you see a pan 1.", "response": _resp(m_purp, "take", "take pan 1 from stoveburner 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 4, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "You pick up the pan 1 from the stoveburner 1.", "response": _resp(m_purp, "ret fridge", "go to fridge 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 5, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "On the fridge 1, you see nothing.", "response": _resp(m_purp, "cool", "cool pan 1 with fridge 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 6, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "You cool the pan 1 using the fridge 1.", "response": _resp(m_purp, "ret dest", "go to countertop 1")},
        {"uid": "g_purp", "traj_uid": "purp_win", "turn_idx": 7, "base_adv": 0.4, "prompt_text": p_purp, "anchor_obs": "On the countertop 1, you see nothing.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(m_purp, "put", "move pan 1 to countertop 1")},
        {"uid": "g_purp", "traj_uid": "purp_fail", "turn_idx": 0, "base_adv": -0.4, "prompt_text": p_purp, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_purp, "idle", "look")},
    ]
    b_purp = _build_batch(tok, rows_purp)
    m_purp_res = apply_progress_credit(b_purp, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True})
    assert m_purp_res["progress_credit/n_aimless_revisit_rows"] == 0.0, m_purp_res
    assert m_purp_res["progress_credit/n_revisit_pos_masked"] == 0.0, m_purp_res
    assert _dec_mean(b_purp, tok, 4) > 0.4 + 1e-4, f"Return to appliance masked: {_dec_mean(b_purp, tok, 4)}"
    assert _dec_mean(b_purp, tok, 6) > 0.4 + 1e-4, f"Return to destination masked: {_dec_mean(b_purp, tok, 6)}"

    # 14) F-RE Test 4: 0/8 All-Fail group (std_g == 0.0, base_adv == 0.0, phi_hwm == 0.0)
    rows_allfail = [
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 0, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "go closed cab", "go to cabinet 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 1, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "The cabinet 1 is closed.", "response": _resp(m_fre_none, "open cab", "open cabinet 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 2, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "The cabinet 1 is open. In it, you see nothing.", "response": _resp(m_fre_none, "revisit forgot cab", "go to cabinet 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 3, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "The cabinet 1 is open. In it, you see nothing.", "response": _resp(m_fre_none, "novel c1", "go to countertop 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 4, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "find pan", "go to stoveburner 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 5, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "On the stoveburner 1, you see a pan 1.", "response": _resp(m_fre_none, "post see sh1", "go to shelf 1")},
        {"uid": "g_af", "traj_uid": "af_0", "turn_idx": 6, "base_adv": 0.0, "prompt_text": p_fre_cool, "anchor_obs": "On the shelf 1, you see nothing.", "response": _resp(m_fre_none, "terminal", "look")},
    ]
    b_af = _build_batch(tok, rows_allfail)
    m_af = apply_progress_credit(b_af, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 10})
    assert m_af["progress_credit/mem_adv_max_diff"] == 0.0, m_af
    assert m_af["progress_credit/n_explore_bonus_rows"] == 3.0, m_af
    expected_af = [0.0, 0.10, 0.0, 0.10, 0.10, 0.0, 0.0]
    for r_i, exp_v in enumerate(expected_af):
        got_v = _dec_mean(b_af, tok, r_i)
        assert abs(got_v - exp_v) < 1e-6, f"All-fail step {r_i}: expected {exp_v}, got {got_v}"

    b_af_cap = _build_batch(tok, rows_allfail)
    m_af_cap = apply_progress_credit(b_af_cap, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 2})
    assert m_af_cap["progress_credit/n_explore_bonus_rows"] == 2.0, m_af_cap
    assert abs(_dec_mean(b_af_cap, tok, 4) - 0.0) < 1e-6, f"Cap=2 failed to drop step 4: {_dec_mean(b_af_cap, tok, 4)}"

    # 15) F-RE Test 5: Mixed-group failing trajectory (phi_hwm == 0.0, base_adv == -0.8) paired with winning traj (+0.8)
    rows_mixed = [
        {"uid": "g_mix_fre", "traj_uid": "m_win", "turn_idx": 0, "base_adv": 0.8, "prompt_text": p_fre_cool, "anchor_obs": "On the stoveburner 1, you see a pan 1.", "response": _resp(m_fre_none, "take", "take pan 1 from stoveburner 1")},
        {"uid": "g_mix_fre", "traj_uid": "m_win", "turn_idx": 1, "base_adv": 0.8, "prompt_text": p_fre_cool, "anchor_obs": "You pick up the pan 1 from the stoveburner 1.", "response": _resp(m_fre_none, "cool", "cool pan 1 with fridge 1")},
        {"uid": "g_mix_fre", "traj_uid": "m_win", "turn_idx": 2, "base_adv": 0.8, "prompt_text": p_fre_cool, "anchor_obs": "You cool the pan 1 using the fridge 1.", "reward": 1.0, "ep_reward": 1.0, "response": _resp(m_fre_none, "put", "move pan 1 to table 1")},
        {"uid": "g_mix_fre", "traj_uid": "m_fail", "turn_idx": 0, "base_adv": -0.8, "prompt_text": p_fre_cool, "anchor_obs": "You are in the middle of a room.", "response": _resp(m_fre_none, "novel c1", "go to countertop 1")},
        {"uid": "g_mix_fre", "traj_uid": "m_fail", "turn_idx": 1, "base_adv": -0.8, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "rev c1", "go to countertop 1")},
        {"uid": "g_mix_fre", "traj_uid": "m_fail", "turn_idx": 2, "base_adv": -0.8, "prompt_text": p_fre_cool, "anchor_obs": "On the countertop 1, you see nothing.", "response": _resp(m_fre_none, "end", "look")},
    ]
    b_mix = _build_batch(tok, rows_mixed)
    m_mix = apply_progress_credit(b_mix, tok, {"lambda_prog": 0.5, "mask_empty_revisit_pos_prog": True, "explore_enable": True, "explore_lambda": 0.10, "explore_max_novel_steps": 10})
    assert m_mix["progress_credit/mem_adv_max_diff"] == 0.0, m_mix
    assert m_mix["progress_credit/n_explore_bonus_rows"] == 1.0, m_mix
    dm_fail_novel = _dec_mean(b_mix, tok, 3)
    dm_fail_rev = _dec_mean(b_mix, tok, 4)
    assert abs((dm_fail_novel - dm_fail_rev) - 0.10) < 1e-5, (dm_fail_novel, dm_fail_rev)
    assert dm_fail_novel < 0.0, f"Failing novel step must remain < 0.0: {dm_fail_novel}"

    # 16) Conflict breakdown diagnostics & aux_out capture (logging-only: advantages unchanged!)
    b_g_diag = _build_batch(tok, rows_g_vs_f)
    aux_g: dict[str, torch.Tensor] = {}
    m_g_diag = apply_unsegmented_broadcast_credit(
        b_g_diag, tok, fc_cfg=fc_fg, prog_cfg=pc_fg, memory_schema="v3_1", aux_out=aux_g
    )
    assert float((b_g_diag.batch["advantages"] - b_unseg.batch["advantages"]).abs().max().item()) == 0.0
    assert "delta_fact" in aux_g and "delta_prog" in aux_g
    assert aux_g["delta_fact"].device.type == "cpu" and aux_g["delta_prog"].device.type == "cpu"
    for pfx in ("unseg_broadcast",):
        for k in (
            f"{pfx}/n_typeI_shield_only_conflict_rows",
            f"{pfx}/n_both_explicit_active_rows",
            f"{pfx}/n_typeII_explicit_conflict_rows",
            f"{pfx}/typeII_explicit_conflict_frac",
            f"{pfx}/n_clip_rev_conflict_rows",
        ):
            assert k in m_g_diag, (k, m_g_diag)
    assert m_g_diag["unseg_broadcast/n_typeII_explicit_conflict_rows"] >= 1.0, m_g_diag

    b_s_diag = _build_batch(tok, rows_g_vs_f)
    aux_s: dict[str, torch.Tensor] = {}
    m_s_diag = apply_token_shuffled_credit(
        b_s_diag, tok, fc_cfg=fc_fg, prog_cfg=pc_fg, memory_schema="v3_1", shuffle_seed=20261219, step_idx=7, aux_out=aux_s
    )
    assert float((b_s_diag.batch["advantages"] - b_shuf.batch["advantages"]).abs().max().item()) == 0.0
    assert m_s_diag["token_shuffle/n_typeII_explicit_conflict_rows"] == m_g_diag["unseg_broadcast/n_typeII_explicit_conflict_rows"]
    assert m_s_diag["token_shuffle/n_typeI_shield_only_conflict_rows"] == m_g_diag["unseg_broadcast/n_typeI_shield_only_conflict_rows"]
    assert m_s_diag["token_shuffle/n_clip_rev_conflict_rows"] == m_g_diag["unseg_broadcast/n_clip_rev_conflict_rows"]
    assert float((aux_s["delta_fact"] - aux_g["delta_fact"]).abs().max().item()) == 0.0
    assert float((aux_s["delta_prog"] - aux_g["delta_prog"]).abs().max().item()) == 0.0

    # Verify Type-I shield-only & clip-reversal breakdown counters explicitly on constructed rows
    p_br = "Your task is to: put a apple in fridge."
    mg_chk = "Status: target=apple -> fridge; holding=apple 1\nEntities: none\nChecked: shelf 1"
    mg_chk0 = "Status: target=apple -> fridge; holding=none\nEntities: none\nChecked: shelf 1"
    rows_brk = [
        {
            "uid": "g_brk", "traj_uid": "brk_t1", "turn_idx": 0, "base_adv": -0.5,
            "prev_memory": "", "prompt_text": p_br,
            "anchor_obs": "On the shelf 1, you see nothing. On table 1, you see a apple 1.",
            "response": _resp(mg_chk0, "pick", "take apple 1 from table 1"),
        },
        {
            "uid": "g_brk", "traj_uid": "brk_t1", "turn_idx": 1, "base_adv": -0.5,
            "prev_memory": mg_chk0, "prompt_text": p_br,
            "anchor_obs": "You pick up the apple 1 from the table 1.",
            "response": _resp(mg_chk, "hold", "go to shelf 2"),
        },
        {
            # Retaining Checked: shelf 1 (prot_mask lifts -0.5 -> 0.0, s_exp=0, s_prot>0) while dropping apple 1 back on table 1 (s_prog<0)
            "uid": "g_brk", "traj_uid": "brk_t1", "turn_idx": 2, "base_adv": -0.5,
            "prev_memory": mg_chk, "prompt_text": p_br,
            "anchor_obs": "On the shelf 2, you see nothing.",
            "response": _resp(mg_chk, "drop wrong", "move apple 1 to table 1"),
        },
        {
            "uid": "g_brk", "traj_uid": "brk_t1", "turn_idx": 3, "base_adv": -0.5,
            "prev_memory": mg_chk, "prompt_text": p_br,
            "anchor_obs": "You move the apple 1 to the table 1.",
            "response": _resp(mg_chk0, "idle", "look"),
        },
        {
            # Clip-reversal induced conflict on winning row: base_adv=+3.155, novel positive write capped at +2.5 (s_fact<0, s_uncap>0) + positive prog (s_prog>0)
            "uid": "g_brk", "traj_uid": "brk_clip", "turn_idx": 0, "base_adv": 0.0,
            "prev_memory": "", "prompt_text": p_br,
            "anchor_obs": "On table 1, you see a apple 1.",
            "response": _resp(mg0, "pick", "take apple 1 from table 1"),
        },
        {
            "uid": "g_brk", "traj_uid": "brk_clip", "turn_idx": 1, "base_adv": 3.155,
            "prev_memory": mg0, "prompt_text": p_br,
            "anchor_obs": "You pick up the apple 1 from the table 1.", "reward": 1.0, "ep_reward": 1.0,
            "response": _resp("Status: target=apple -> fridge; holding=apple 1\nEntities: none\nChecked: none", "deliver", "move apple 1 to fridge 1"),
        },
    ]
    b_brk = _build_batch(tok, rows_brk)
    fc_brk = {**fc_fg, "checked_retention_enable": True}
    m_brk = apply_unsegmented_broadcast_credit(b_brk, tok, fc_cfg=fc_brk, prog_cfg=pc_fg, memory_schema="v3_1")
    assert m_brk["unseg_broadcast/n_typeI_shield_only_conflict_rows"] >= 1.0, m_brk
    assert m_brk["unseg_broadcast/n_clip_rev_conflict_rows"] >= 1.0, m_brk

    print("Progress credit metrics (Pick2):", m1)
    print("Progress credit metrics (Cool + Both):", m_b_p)
    print("Progress credit metrics (case_0004 cross-receptacle):", m_c4)
    print("Progress credit metrics (unclosed mem):", m_unclosed)
    print("Progress credit metrics (aux-only clip):", m_clip)
    print("Unsegmented Arm G metrics:", m_g)
    print("F-RE metrics (rev/purp/allfail/mixed):", m_rev_mask, m_purp_res, m_af, m_mix)
    print("ALL 23 PROGRESS CREDIT (INCL. F-RE), CROSS-RECEPTACLE, AUX-CLIP, UNSEG-G & 2-CHANNEL ORTHOGONALITY UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
