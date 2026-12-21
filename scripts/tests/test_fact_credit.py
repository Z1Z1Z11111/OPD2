#!/usr/bin/env python3
"""Real Qwen2.5-1.5B tokenizer unit tests for `apply_minimal_fact_memory_credit` (`L_fact`)."""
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

from agent_system.memory.self_memory import validate_v3_1_memory, validate_v3_memory
try:
    from verl import DataProto
except ModuleNotFoundError:
    # Login-node CPU fallback when `ray`/`tensordict` live on compute-node `/tmp/opd-grpo-check-env`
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
from verl.trainer.ppo.fact_credit import (
    apply_fact_memory_credit,
    apply_minimal_fact_memory_credit,
    apply_unified_fact_memory_credit,
    canonical_held_entity,
    extract_fixed_goal_text,
    extract_goal_required_transform,
    parse_held_entity_and_state,
    parse_structured_goal,
)
from verl.trainer.ppo.mem_branch import find_memory_token_span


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
        n = len(ids)
        responses[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn[i, l_p : l_p + n] = 1
        rmask[i, :n] = 1
        adv[i, :n] = float(r["base_adv"])

    input_ids = torch.cat([prompts, responses], dim=1)
    non_tensors = {
        "anchor_obs": np.array([r.get("anchor_obs", "") for r in rows], dtype=object),
        "prev_memory": np.array([r.get("prev_memory", "") for r in rows], dtype=object),
        "prompt_text": np.array([r.get("prompt_text", "") for r in rows], dtype=object),
        "traj_uid": np.array([r.get("traj_uid", f"traj_{i}") for i, r in enumerate(rows)], dtype=object),
        "turn_idx": np.array([int(r.get("turn_idx", 0)) for r in rows], dtype=np.int32),
        "is_adjust_copy": np.array([bool(r.get("is_copy", False)) for r in rows], dtype=bool),
    }
    return DataProto.from_dict(
        tensors={
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attn,
            "response_mask": rmask,
            "advantages": adv,
        },
        non_tensors=non_tensors,
    )


def main() -> None:
    tok_path = os.environ.get("TEST_TOKENIZER_PATH") or os.environ.get("MODEL_PATH") or str(ROOT / "models/Qwen2.5-1.5B-Instruct")
    tok = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)

    assert canonical_held_entity("apple 1 [state=clean]") == "apple 1"
    assert canonical_held_entity("none") == "none"
    assert canonical_held_entity("clean mug 2") == "mug 2"

    rows = [
        # 0: Winning trajectory (+1.2) with dual_write_held_and_entities after take soapbar 4
        {
            "base_adv": 1.2,
            "anchor_obs": "You pick up the soapbar 4 from the countertop 1.",
            "prev_memory": "Status: target=2 soapbar -> garbagecan 1; holding=none\nEntities: soapbar 4 [loc=countertop 1]\nChecked: toilet 1",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan 1; holding=soapbar 4\n"
                "Entities: soapbar 4 [loc=countertop 1]\nChecked: toilet 1\n</memory>"
                "<think>Go to garbagecan 1.</think><action>go to garbagecan 1</action>"
            ),
        },
        # 1: Winning trajectory (+1.1) with post-move stale holding=soapbar 4
        {
            "base_adv": 1.1,
            "anchor_obs": "You move the soapbar 4 to the garbagecan 1.",
            "prev_memory": "Status: target=2 soapbar -> garbagecan 1; holding=soapbar 4\nEntities: none\nChecked: toilet 1",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan 1; holding=soapbar 4\n"
                "Entities: none\nChecked: toilet 1\n</memory>"
                "<think>Search countertop 2.</think><action>go to countertop 2</action>"
            ),
        },
        # 2: Losing trajectory (-0.9) with clean target take plate 1 + removal from Entities -> none
        {
            "base_adv": -0.9,
            "anchor_obs": "You pick up the plate 1 from the countertop 2.",
            "prev_memory": "Status: target=clean plate -> diningtable; holding=none\nEntities: plate 1 [loc=countertop 2]\nChecked: sinkbasin 1",
            "response": (
                "<memory>\nStatus: target=clean plate -> diningtable; holding=plate 1\n"
                "Entities: none\nChecked: sinkbasin 1\n</memory>"
                "<think>Go to sinkbasin 1.</think><action>go to sinkbasin 1</action>"
            ),
        },
        # 3: Losing trajectory (-0.9) with clean non-target clutter take mug 3 (target is ladle) -> neutralized to 0.0, NOT positive!
        {
            "base_adv": -0.9,
            "anchor_obs": "You pick up the mug 3 from the sinkbasin 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: sinkbasin 1",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=mug 3\n"
                "Entities: none\nChecked: sinkbasin 1\n</memory>"
                "<think>Put mug down.</think><action>move mug 3 to sinkbasin 1</action>"
            ),
        },
        # 4, 5, 6: Three clean target moves on same traj_uid -> first 2 get +0.375, 3rd is capped (no farming!)
        *[
            {
                "base_adv": -0.8,
                "traj_uid": "same_traj_farm_check",
                "anchor_obs": "You move the plate 1 to the diningtable 1.",
                "prev_memory": "Status: target=clean plate -> diningtable; holding=plate 1\nEntities: none\nChecked: sinkbasin 1",
                "response": (
                    "<memory>\nStatus: target=clean plate -> diningtable; holding=none\n"
                    "Entities: none\nChecked: sinkbasin 1\n</memory>"
                    "<think>Done.</think><action>look</action>"
                ),
            }
            for _ in range(3)
        ],
        # 7: Failed take ("Nothing happens.") where model hallucinated holding=egg 1
        {
            "base_adv": 0.9,
            "anchor_obs": "Nothing happens.",
            "prev_memory": "Status: target=hot egg -> fridge; holding=none\nEntities: none\nChecked: countertop 1",
            "response": (
                "<memory>\nStatus: target=hot egg -> fridge; holding=egg 1\n"
                "Entities: none\nChecked: countertop 1\n</memory>"
                "<think>Go to microwave 1.</think><action>go to microwave 1</action>"
            ),
        },
        # 8: Clean post-clean state bracket `holding=apple 1 [state=clean]` -> NO false penalty!
        {
            "base_adv": 1.0,
            "anchor_obs": "You clean the apple 1 using the sinkbasin 1.",
            "prev_memory": "Status: target=clean apple -> diningtable; holding=apple 1\nEntities: none\nChecked: fridge 1",
            "response": (
                "<memory>\nStatus: target=clean apple -> diningtable; holding=apple 1 [state=clean]\n"
                "Entities: none\nChecked: fridge 1\n</memory>"
                "<think>Go to diningtable 1.</think><action>go to diningtable 1</action>"
            ),
        },
        # 9: Copy-padded row (`is_copy=True`) -> untouched!
        {
            "base_adv": 0.0,
            "is_copy": True,
            "anchor_obs": "You pick up the soapbar 4 from the countertop 1.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan 1; holding=none\n"
                "Entities: soapbar 4 [loc=countertop 1]\nChecked: none\n</memory>"
                "<think>x</think><action>look</action>"
            ),
        },
    ]

    dp = _build_batch(tok, rows)
    orig_adv = dp.batch["advantages"].clone()
    metrics = apply_minimal_fact_memory_credit(
        batch=dp,
        tokenizer=tok,
        pos_adv=0.75,
        neg_adv=1.0,
        max_abs_adv=2.5,
        max_move_pos_per_traj=2,
        memory_schema="v3_1",
    )
    print("L_fact metrics:", metrics)
    assert metrics["fact_credit/act_adv_max_diff"] == 0.0

    new_adv = dp.batch["advantages"]
    # Verify <think><action> untouched on every row
    for i in range(len(rows)):
        vlen = int(dp.batch["response_mask"][i].sum().item())
        ids = dp.batch["responses"][i, :vlen].tolist()
        sp = find_memory_token_span(ids, tok)
        assert sp is not None
        assert torch.allclose(new_adv[i, sp[1] : vlen], orig_adv[i, sp[1] : vlen]), f"Row {i} action adv modified!"

    # Row 0: dual_write on winning traj -> min adv inside <memory> flipped to -1.0!
    assert float(new_adv[0].min().item()) == -1.0, new_adv[0]
    # Row 1: stale move holding on winning traj -> min adv flipped to -1.0!
    assert float(new_adv[1].min().item()) == -1.0, new_adv[1]
    # Row 2: clean target take on losing traj -> max adv lifted to +0.75!
    assert abs(float(new_adv[2].max().item()) - 0.75) < 1e-5, new_adv[2]
    # Row 3: clutter take on losing traj -> max adv neutralized to 0.0 (NOT > 0)!
    vlen3 = int(dp.batch["response_mask"][3].sum().item())
    assert float(new_adv[3, :vlen3].max().item()) == 0.0, new_adv[3, :vlen3]
    # Rows 4, 5 get +0.375; Row 6 (3rd move on same traj) is capped to 0.0 neutralization (no positive farming!)
    assert abs(float(new_adv[4].max().item()) - 0.375) < 1e-5
    assert abs(float(new_adv[5].max().item()) - 0.375) < 1e-5
    vlen6 = int(dp.batch["response_mask"][6].sum().item())
    assert float(new_adv[6, :vlen6].max().item()) == 0.0, new_adv[6, :vlen6]
    # Row 7: failed take hallucination -> penalized to -1.0!
    assert float(new_adv[7].min().item()) == -1.0
    # Row 8: clean bracket `holding=apple 1 [state=clean]` -> zero penalty (all valid tokens remain +1.0)!
    vlen8 = int(dp.batch["response_mask"][8].sum().item())
    assert torch.allclose(new_adv[8, :vlen8], orig_adv[8, :vlen8])
    # Row 9: is_copy -> all 0.0
    assert float(new_adv[9].abs().max().item()) == 0.0

    print("ALL 10 MINIMAL L_FACT UNIT TESTS PASSED!")
    _run_unified_tests(tok)


def _find_substr_tok_indices(tok, ids: list[int], needle: str) -> list[int]:
    full = ""
    ranges = []
    for idx, tid in enumerate(ids):
        piece = tok.decode([tid], skip_special_tokens=False)
        s = len(full)
        full += piece
        ranges.append((s, len(full), idx))
    pos = full.find(needle)
    assert pos != -1, f"Substring {needle!r} not found in {full!r}"
    end = pos + len(needle)
    return [idx for s, e, idx in ranges if e > pos and s < end]


def _run_unified_tests(tok) -> None:
    assert parse_held_entity_and_state("heated mug 2") == ("mug 2", "hot")
    assert parse_held_entity_and_state("ladle 1 [state=cleaned]") == ("ladle 1", "clean")
    assert extract_fixed_goal_text("You are an agent. Your task is to: clean some ladle and put it in diningtable.\nPrior") == (
        "clean some ladle and put it in diningtable."
    )
    assert extract_goal_required_transform("clean some ladle and put it in diningtable.") == "clean"
    assert extract_goal_required_transform("put a hot egg in fridge.") == "hot"
    assert extract_goal_required_transform("put two soapbar in garbagecan.") == ""

    goal_clean_ladle = "You are an expert interactive decision agent. Your task is to: clean some ladle and put it in diningtable."
    goal_pick2_soap = "You are an expert interactive decision agent. Your task is to: put two soapbar in garbagecan."
    goal_cool_pan = "You are an expert interactive decision agent. Your task is to: put a cool pan in stoveburner."

    u_rows = [
        # U0: Anti-reward-hacking! Winning trajectory (+1.2) picks up clutter `mug 3` AND tampers `target=mug -> diningtable`
        # Immutable `orig_goal_text` catches `mug 3` as clutter -> `holding=mug 3` tokens strictly zeroed to 0.0!
        {
            "traj_uid": "u_tamper",
            "turn_idx": 1,
            "base_adv": 1.2,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You pick up the mug 3 from the sinkbasin 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=mug -> diningtable; holding=mug 3\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Carry mug.</think><action>go to diningtable 1</action>"
            ),
        },
        # U1..U6: Multi-turn trajectory `u_ladle` (sighting -> take -> clean -> drop-state-err vs oscillation check)
        # U1 (turn 1): Sighting `ladle 1` + distractor `mug 1` on `countertop 2`, plus empty `drawer 5` (`The drawer 5 is open...`)
        # Actually test sighting + Checked on losing traj (-0.6): `ladle 1 [loc=countertop 2]` -> +0.75, `mug 1 [loc=countertop 2]` -> 0.0!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 1,
            "base_adv": -0.6,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "On the countertop 2, you see a ladle 1, and a mug 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=none\n"
                "Entities: ladle 1 [loc=countertop 2]; mug 1 [loc=countertop 2]\nChecked: none\n</memory>"
                "<think>Take ladle 1.</think><action>take ladle 1 from countertop 2</action>"
            ),
        },
        # U2 (turn 2): Clean goal `take ladle 1` + removal from `Entities: none` -> `+0.75`!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 2,
            "base_adv": -0.6,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You pick up the ladle 1 from the countertop 2.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: ladle 1 [loc=countertop 2]\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=ladle 1\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Go to sink.</think><action>go to sinkbasin 1</action>"
            ),
        },
        # U3 (turn 3): Clean transform (`You clean the ladle 1 using the sinkbasin 1.`) + `[state=clean]` -> `+0.75` (`n_state_pos`)!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 3,
            "base_adv": -0.6,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You clean the ladle 1 using the sinkbasin 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=ladle 1\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=ladle 1 [state=clean]\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Go to diningtable 1.</think><action>go to diningtable 1</action>"
            ),
        },
        # U4 (turn 4): Next step while still holding cleaned `ladle 1`, model FORGETS `[state=clean]` (`holding=ladle 1`) -> `-0.75`!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 4,
            "base_adv": 1.1,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You arrive at diningtable 1. On the diningtable 1, you see nothing.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=ladle 1 [state=clean]\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=ladle 1\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Put ladle down.</think><action>move ladle 1 to diningtable 1</action>"
            ),
        },
        # U5 (turn 5): First goal `move ladle 1 to diningtable 1` -> `holding=none` gets `+0.75`!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 5,
            "base_adv": -0.6,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You move the ladle 1 to the diningtable 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=ladle 1 [state=clean]\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Check.</think><action>look</action>"
            ),
        },
        # U6 (turn 6): Oscillation attempt! Re-takes `ladle 1` (already `[state=clean]`) on same traj -> already in `novel_facts`, NO second `+0.75`!
        {
            "traj_uid": "u_ladle",
            "turn_idx": 6,
            "base_adv": -0.6,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "You pick up the ladle 1 from the diningtable 1.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=ladle 1 [state=clean]\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Oscillate.</think><action>move ladle 1 to diningtable 1</action>"
            ),
        },
        # U7 & U8: Pick2 distinct instances (`soapbar 1` then `soapbar 2`) on same `traj_uid` -> BOTH get `+0.75`!
        {
            "traj_uid": "u_pick2",
            "turn_idx": 1,
            "base_adv": -0.5,
            "prompt_text": goal_pick2_soap,
            "anchor_obs": "You pick up the soapbar 1 from the countertop 1.",
            "prev_memory": "Status: target=2 soapbar -> garbagecan; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan; holding=soapbar 1\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Drop 1.</think><action>go to garbagecan 1</action>"
            ),
        },
        {
            "traj_uid": "u_pick2",
            "turn_idx": 2,
            "base_adv": -0.5,
            "prompt_text": goal_pick2_soap,
            "anchor_obs": "You move the soapbar 1 to the garbagecan 1.",
            "prev_memory": "Status: target=2 soapbar -> garbagecan; holding=soapbar 1\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Find 2nd.</think><action>go to sinkbasin 1</action>"
            ),
        },
        {
            "traj_uid": "u_pick2",
            "turn_idx": 3,
            "base_adv": -0.5,
            "prompt_text": goal_pick2_soap,
            "anchor_obs": "You pick up the soapbar 2 from the sinkbasin 1.",
            "prev_memory": "Status: target=2 soapbar -> garbagecan; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 soapbar -> garbagecan; holding=soapbar 2\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Drop 2.</think><action>go to garbagecan 1</action>"
            ),
        },
        # U10 & U11: Checked line-local isolation!
        # U10 (turn 1): `The drawer 5 is open. In it, you see nothing.` AND `The fridge 1 is closed.`
        # Model writes `Checked: drawer 5, fridge 1` on winning traj (+1.0):
        # `drawer 5` -> +1.75 (+1.0 + 0.75); premature `fridge 1` -> -0.75; `Status:` & `Entities:` untouched (+1.0)!
        {
            "traj_uid": "u_checked",
            "turn_idx": 1,
            "base_adv": 1.0,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "The drawer 5 is open. In it, you see nothing. The fridge 1 is closed.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=none\n"
                "Entities: none\nChecked: drawer 5, fridge 1\n</memory>"
                "<think>Next.</think><action>go to countertop 1</action>"
            ),
        },
        # U11 (turn 2): Next turn, `fridge 1` is merely carried over in `Checked: drawer 5, fridge 1` -> `0.0` (no repeated -0.75 wipeout, no +1.0 free-ride!)
        {
            "traj_uid": "u_checked",
            "turn_idx": 2,
            "base_adv": 1.0,
            "prompt_text": goal_clean_ladle,
            "anchor_obs": "On the countertop 1, you see nothing.",
            "prev_memory": "Status: target=clean ladle -> diningtable; holding=none\nEntities: none\nChecked: drawer 5, fridge 1",
            "response": (
                "<memory>\nStatus: target=clean ladle -> diningtable; holding=none\n"
                "Entities: none\nChecked: drawer 5, fridge 1\n</memory>"
                "<think>Next.</think><action>go to cabinet 1</action>"
            ),
        },
        # U12: Non-goal side transform (`clean pan 1` when goal is `put a cool pan in stoveburner.`) -> `0.0` neutral!
        # Plus hallucinated `[state=hot]` test in U13!
        {
            "traj_uid": "u_side_tr",
            "turn_idx": 1,
            "base_adv": 0.9,
            "prompt_text": goal_cool_pan,
            "anchor_obs": "You pick up the pan 1 from the stoveburner 1. You clean the pan 1 using the sinkbasin 1.",
            "prev_memory": "Status: target=cool pan -> stoveburner; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=cool pan -> stoveburner; holding=pan 1 [state=clean]\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Go fridge.</think><action>go to fridge 1</action>"
            ),
        },
        {
            "traj_uid": "u_hall_tr",
            "turn_idx": 1,
            "base_adv": 0.9,
            "prompt_text": goal_cool_pan,
            "anchor_obs": "You pick up the pan 1 from the stoveburner 1.",
            "prev_memory": "Status: target=cool pan -> stoveburner; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=cool pan -> stoveburner; holding=pan 1 [state=cool]\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Put back.</think><action>move pan 1 to stoveburner 1</action>"
            ),
        },
    ]

    udp = _build_batch(tok, u_rows)
    u_orig = udp.batch["advantages"].clone()
    u_metrics = apply_fact_memory_credit(
        batch=udp,
        tokenizer=tok,
        fc_cfg={"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5},
        memory_schema="v3_1",
    )
    print("Unified L_fact metrics:", u_metrics)
    assert u_metrics["fact_credit/act_adv_max_diff"] == 0.0

    u_adv = udp.batch["advantages"]
    for i in range(len(u_rows)):
        vlen = int(udp.batch["response_mask"][i].sum().item())
        ids = udp.batch["responses"][i, :vlen].tolist()
        sp = find_memory_token_span(ids, tok)
        assert sp is not None
        assert torch.allclose(u_adv[i, sp[1] : vlen], u_orig[i, sp[1] : vlen]), f"Unified row {i} action adv modified!"

    # U0: tampered target=mug + clutter mug 3 on winning traj (+1.2) -> mug 3 tokens strictly 0.0!
    ids0 = udp.batch["responses"][0, : int(udp.batch["response_mask"][0].sum().item())].tolist()
    for ti in _find_substr_tok_indices(tok, ids0, "mug 3"):
        assert float(u_adv[0, ti].item()) == 0.0, f"U0 mug 3 token not zeroed: {u_adv[0, ti]}"

    # U1: sighting `ladle 1 [loc=countertop 2]` -> +0.75; distractor `mug 1 [loc=countertop 2]` -> 0.0
    ids1 = udp.batch["responses"][1, : int(udp.batch["response_mask"][1].sum().item())].tolist()
    ladle_toks = _find_substr_tok_indices(tok, ids1, "ladle 1 [loc=countertop 2]")
    mug_toks = _find_substr_tok_indices(tok, ids1, "mug 1 [loc=countertop 2]")
    assert any(abs(float(u_adv[1, ti].item()) - 0.75) < 1e-5 for ti in ladle_toks)
    assert all(float(u_adv[1, ti].item()) == 0.0 for ti in mug_toks if ti not in ladle_toks)

    # U2: clean goal take -> +0.75; U3: clean transform `[state=clean]` -> +0.75; U4: forgotten `[state=clean]` -> -0.75
    assert abs(float(u_adv[2].max().item()) - 0.75) < 1e-5
    assert abs(float(u_adv[3].max().item()) - 0.75) < 1e-5
    assert abs(float(u_adv[4].min().item()) - (-0.75)) < 1e-5

    # U5: first goal move -> +0.75 (same single lambda = 0.75, NOT half!); U6: oscillated re-take -> NO positive bonus (max == 0.0 from padding, valid tokens == -0.6)
    assert abs(float(u_adv[5].max().item()) - 0.75) < 1e-5
    vlen6 = int(udp.batch["response_mask"][6].sum().item())
    assert torch.allclose(u_adv[6, :vlen6], u_orig[6, :vlen6]), f"U6 oscillation got bonus: {u_adv[6, :vlen6]}"

    # U7, U8, U9: Pick2 soapbar 1 take (+0.75), soapbar 1 move (+0.75), soapbar 2 take (+0.75)!
    assert abs(float(u_adv[7].max().item()) - 0.75) < 1e-5
    assert abs(float(u_adv[8].max().item()) - 0.75) < 1e-5
    assert abs(float(u_adv[9].max().item()) - 0.75) < 1e-5

    # U10: Checked line-local isolation! `drawer 5` -> 1.75, premature `fridge 1` -> -0.75, `Status:` remains +1.0!
    ids10 = udp.batch["responses"][10, : int(udp.batch["response_mask"][10].sum().item())].tolist()
    st_toks10 = _find_substr_tok_indices(tok, ids10, "Status: target=clean ladle")
    dr_toks10 = _find_substr_tok_indices(tok, ids10, "drawer 5")
    fr_toks10 = _find_substr_tok_indices(tok, ids10, "fridge 1")
    assert all(abs(float(u_adv[10, ti].item()) - 1.0) < 1e-5 for ti in st_toks10)
    assert any(abs(float(u_adv[10, ti].item()) - 1.75) < 1e-5 for ti in dr_toks10)
    assert any(abs(float(u_adv[10, ti].item()) - (-0.75)) < 1e-5 for ti in fr_toks10)

    # U11: Carried-over uninspected `fridge 1` -> 0.0 (NOT -0.75!), `Status:` remains +1.0!
    assert float(u_adv[11].min().item()) >= 0.0
    ids11 = udp.batch["responses"][11, : int(udp.batch["response_mask"][11].sum().item())].tolist()
    fr_toks11 = _find_substr_tok_indices(tok, ids11, "fridge 1")
    assert any(float(u_adv[11, ti].item()) == 0.0 for ti in fr_toks11)

    # U12: Non-goal side transform (`clean` in `cool pan` task) -> 0.0 neutral; U13: hallucinated `[state=cool]` -> -0.75!
    ids12 = udp.batch["responses"][12, : int(udp.batch["response_mask"][12].sum().item())].tolist()
    for ti in _find_substr_tok_indices(tok, ids12, "pan 1 [state=clean]"):
        assert float(u_adv[12, ti].item()) == 0.0
    assert abs(float(u_adv[13].min().item()) - (-0.75)) < 1e-5

    print("ALL 14 UNIFIED L_FACT UNIT TESTS PASSED!")
    _run_v2_retention_and_bugfix_tests(tok)


def _run_v2_retention_and_bugfix_tests(tok) -> None:
    # Bug #2: `holding=hot apple 1` + `Entities: apple 1 [loc=...]` MUST fail dual_write validation!
    ok_hot, err_hot = validate_v3_1_memory(
        "Status: target=hot apple -> fridge; holding=hot apple 1\n"
        "Entities: apple 1 [loc=countertop 1]\n"
        "Checked: none",
        is_initial_step=False,
    )
    assert not ok_hot and "dual_write_held_and_entities:apple 1" in err_hot, (ok_hot, err_hot)

    ok_v3_hot, err_v3_hot = validate_v3_memory(
        "Status: holding=clean butterknife 2\n"
        "Entities: butterknife 2 [loc=countertop 1]\n"
        "RuledOut: none",
        is_initial_step=False,
    )
    assert not ok_v3_hot and "dual_write_held_and_entities:butterknife 2" in err_v3_hot, (ok_v3_hot, err_v3_hot)

    goal_alarm = "You are an expert interactive decision agent. Your task is to: put two alarmclock in dresser."
    goal_look_cd = "You are an expert interactive decision agent. Your task is to: examine the cd with the desklamp."
    prev_3_alarms = (
        "Status: target=2 alarmclock -> dresser; holding=none\n"
        "Entities: alarmclock 1 [loc=desk 1]; alarmclock 2 [loc=desk 1]; alarmclock 3 [loc=desk 1]\n"
        "Checked: desk 1, bed 1"
    )

    # Goal-parsing regression: articles (`a`/`an`/`the`/`some`) must NOT strip leading letters (`alarmclock`, `armchair`)
    gs_look_a = parse_structured_goal("look at alarmclock under the desklamp.")
    assert gs_look_a["manip"] == "alarmclock" and gs_look_a["dest"] == "desklamp" and gs_look_a["is_look"], gs_look_a
    gs_arm1 = parse_structured_goal("put a cellphone in armchair.")
    assert gs_arm1["manip"] == "cellphone" and gs_arm1["dest"] == "armchair", gs_arm1
    gs_arm2 = parse_structured_goal("put some remotecontrol on armchair.")
    assert gs_arm2["manip"] == "remotecontrol" and gs_arm2["dest"] == "armchair", gs_arm2

    r_rows = [
        # R0: turn 0 public sighting on desk 1 for `r_alarm_wipe`
        {
            "traj_uid": "r_alarm_wipe",
            "turn_idx": 0,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "On the desk 1, you see a alarmclock 1, a alarmclock 2, and a alarmclock 3.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1]; alarmclock 2 [loc=desk 1]; alarmclock 3 [loc=desk 1]\n"
                "Checked: desk 1\n</memory><think>Take 1.</think><action>take alarmclock 1 from desk 1</action>"
            ),
        },
        # R1 (Codex case_0052 bad wipe, base_adv=-0.60): takes `alarmclock 1` and WIPES `Entities: none`
        # `holding=alarmclock 1` -> +0.75; `Entities: none` -> PENALIZED (-0.60 - 0.75 = -1.35), NOT +0.75!
        {
            "traj_uid": "r_alarm_wipe",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "You pick up the alarmclock 1 from the desk 1.",
            "prev_memory": prev_3_alarms,
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=alarmclock 1\n"
                "Entities: none\nChecked: desk 1, bed 1\n</memory>"
                "<think>Go to dresser 1.</think><action>go to dresser 1</action>"
            ),
        },
        # R2: turn 0 public sighting on desk 1 for `r_alarm_keep`
        {
            "traj_uid": "r_alarm_keep",
            "turn_idx": 0,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "On the desk 1, you see a alarmclock 1, a alarmclock 2, and a alarmclock 3.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1]; alarmclock 2 [loc=desk 1]; alarmclock 3 [loc=desk 1]\n"
                "Checked: desk 1\n</memory><think>Take 1.</think><action>take alarmclock 1 from desk 1</action>"
            ),
        },
        # R3 (Codex case_0052 good retention, base_adv=-0.60): takes `alarmclock 1` and RETAINS `alarmclock 2` & `alarmclock 3`
        # `holding=alarmclock 1` -> +0.75; retained `alarmclock 2` & `alarmclock 3` -> PROTECTED at 0.0 (NOT -0.60)!
        {
            "traj_uid": "r_alarm_keep",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "You pick up the alarmclock 1 from the desk 1.",
            "prev_memory": prev_3_alarms,
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=alarmclock 1\n"
                "Entities: alarmclock 2 [loc=desk 1]; alarmclock 3 [loc=desk 1]\nChecked: desk 1, bed 1\n</memory>"
                "<think>Go to dresser 1.</think><action>go to dresser 1</action>"
            ),
        },
        # R4..R6 (Pick2 `placed` verification, bare post-delivery neutralization, and re-take revocation):
        # R4 (turn 1): Hallucinated `state=placed` on `desk 1` (wrong receptacle, never delivered!) -> PENALIZED -0.75!
        {
            "traj_uid": "r_placed_check",
            "turn_idx": 1,
            "base_adv": 1.0,
            "prompt_text": goal_alarm,
            "anchor_obs": "On the desk 1, you see a alarmclock 1, and a alarmclock 2.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1, state=placed]; alarmclock 2 [loc=desk 1]\nChecked: none\n</memory>"
                "<think>Take 1.</think><action>take alarmclock 1 from desk 1</action>"
            ),
        },
        # R5 (turn 2): Takes `alarmclock 1` cleanly while keeping `alarmclock 2`
        {
            "traj_uid": "r_placed_check",
            "turn_idx": 2,
            "base_adv": -0.5,
            "prompt_text": goal_alarm,
            "anchor_obs": "You pick up the alarmclock 1 from the desk 1.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: alarmclock 1 [loc=desk 1]; alarmclock 2 [loc=desk 1]\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=alarmclock 1\n"
                "Entities: alarmclock 2 [loc=desk 1]\nChecked: none\n</memory>"
                "<think>Deliver 1.</think><action>go to dresser 1</action>"
            ),
        },
        # R6 (turn 3): Delivers `alarmclock 1` to `dresser 1` and writes verified `[loc=dresser 1, state=placed]` -> +0.75!
        {
            "traj_uid": "r_placed_check",
            "turn_idx": 3,
            "base_adv": -0.5,
            "prompt_text": goal_alarm,
            "anchor_obs": "You move the alarmclock 1 to the dresser 1.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=alarmclock 1\nEntities: alarmclock 2 [loc=desk 1]\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=dresser 1, state=placed]; alarmclock 2 [loc=desk 1]\nChecked: none\n</memory>"
                "<think>Go back to desk 1.</think><action>go to desk 1</action>"
            ),
        },
        # R7 (separate traj): Delivers `alarmclock 1` to `dresser 1` and writes BARE `alarmclock 1 [loc=dresser 1]` (no `state=placed`) on winning traj (+1.0)
        # Bare delivered item MUST be zeroed (0.0), NOT rewarded +1.75!
        {
            "traj_uid": "r_bare_deliv",
            "turn_idx": 1,
            "base_adv": 1.0,
            "prompt_text": goal_alarm,
            "anchor_obs": "You move the alarmclock 1 to the dresser 1.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=alarmclock 1\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=dresser 1]\nChecked: none\n</memory>"
                "<think>Search.</think><action>go to desk 1</action>"
            ),
        },
        # R8 & R9 (Look task `desklamp` disambiguation):
        # R8 (turn 1): Sighting `desklamp 1 [loc=desk 1]` in `Entities:` on losing traj (-0.5) -> +0.75 (allowed tool location!)
        {
            "traj_uid": "r_look_lamp",
            "turn_idx": 1,
            "base_adv": -0.5,
            "prompt_text": goal_look_cd,
            "anchor_obs": "On the desk 1, you see a desklamp 1.",
            "prev_memory": "Status: target=cd -> desklamp; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=cd -> desklamp; holding=none\n"
                "Entities: desklamp 1 [loc=desk 1]\nChecked: none\n</memory>"
                "<think>Find cd.</think><action>go to drawer 1</action>"
            ),
        },
        # R9 (turn 2): Mistakenly picks up `desklamp 1` (`holding=desklamp 1`) on winning traj (+1.0) -> ZEROED (0.0), NEVER +1.75!
        {
            "traj_uid": "r_look_lamp",
            "turn_idx": 2,
            "base_adv": 1.0,
            "prompt_text": goal_look_cd,
            "anchor_obs": "You pick up the desklamp 1 from the desk 1.",
            "prev_memory": "Status: target=cd -> desklamp; holding=none\nEntities: desklamp 1 [loc=desk 1]\nChecked: none",
            "response": (
                "<memory>\nStatus: target=cd -> desklamp; holding=desklamp 1\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Put lamp back.</think><action>move desklamp 1 to desk 1</action>"
            ),
        },
        # R10 & R11: Partial omission protection (keep `alarmclock 2`, drop `alarmclock 3` -> `alarmclock 2` MUST stay 0.0, NOT -1.35!)
        {
            "traj_uid": "r_partial_omit",
            "turn_idx": 0,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "On the desk 1, you see a alarmclock 1, a alarmclock 2, and a alarmclock 3.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1]; alarmclock 2 [loc=desk 1]; alarmclock 3 [loc=desk 1]\n"
                "Checked: desk 1\n</memory><think>Take 1.</think><action>take alarmclock 1 from desk 1</action>"
            ),
        },
        {
            "traj_uid": "r_partial_omit",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "You pick up the alarmclock 1 from the desk 1.",
            "prev_memory": prev_3_alarms,
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=alarmclock 1\n"
                "Entities: alarmclock 2 [loc=desk 1]\nChecked: desk 1, bed 1\n</memory>"
                "<think>Go to dresser 1.</think><action>go to dresser 1</action>"
            ),
        },
        # R12 & R13: Unobserved hallucinated `alarmclock 9 [loc=bed 1]` in prev_memory cleared to `Entities: none` -> MUST NOT penalize!
        {
            "traj_uid": "r_halluc_non_retain",
            "turn_idx": 0,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "On the desk 1, you see a alarmclock 1.",
            "prev_memory": "Status: target=2 alarmclock -> dresser; holding=none\nEntities: none\nChecked: none",
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1]; alarmclock 9 [loc=bed 1]\n"
                "Checked: desk 1\n</memory><think>Take 1.</think><action>take alarmclock 1 from desk 1</action>"
            ),
        },
        {
            "traj_uid": "r_halluc_non_retain",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_alarm,
            "anchor_obs": "You pick up the alarmclock 1 from the desk 1.",
            "prev_memory": (
                "Status: target=2 alarmclock -> dresser; holding=none\n"
                "Entities: alarmclock 1 [loc=desk 1]; alarmclock 9 [loc=bed 1]\nChecked: desk 1"
            ),
            "response": (
                "<memory>\nStatus: target=2 alarmclock -> dresser; holding=alarmclock 1\n"
                "Entities: none\nChecked: desk 1\n</memory>"
                "<think>Go to dresser 1.</think><action>go to dresser 1</action>"
            ),
        },
    ]

    rdp = _build_batch(tok, r_rows)
    r_metrics = apply_fact_memory_credit(
        batch=rdp,
        tokenizer=tok,
        fc_cfg={"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5},
        memory_schema="v3_1",
    )
    print("Repaired v2 Unified L_fact metrics:", r_metrics)
    assert r_metrics["fact_credit/act_adv_max_diff"] == 0.0
    assert r_metrics["fact_credit/aux_to_grpo_abs_ratio"] > 0.0, r_metrics
    assert r_metrics["fact_credit/n_retain_partial_omit"] == 1.0, r_metrics
    assert r_metrics["fact_credit/n_retain_del_neg"] == 2.0, r_metrics
    r_adv = rdp.batch["advantages"]

    # R1: Codex case_0052 good bad-wipe (`Entities: none` -> -1.35)
    ids_r1 = rdp.batch["responses"][1, : int(rdp.batch["response_mask"][1].sum().item())].tolist()
    ent_none_toks = _find_substr_tok_indices(tok, ids_r1, "Entities: none")
    assert any(abs(float(r_adv[1, ti].item()) - (-1.35)) < 1e-5 for ti in ent_none_toks), r_adv[1]

    # R3: Codex case_0052 good retention -> `holding=alarmclock 1` is +0.75, AND `alarmclock 2` & `alarmclock 3` are protected at 0.0!
    ids_r3 = rdp.batch["responses"][3, : int(rdp.batch["response_mask"][3].sum().item())].tolist()
    h1_toks = _find_substr_tok_indices(tok, ids_r3, "alarmclock 1")
    a2_toks = _find_substr_tok_indices(tok, ids_r3, "alarmclock 2 [loc=desk 1]")
    a3_toks = _find_substr_tok_indices(tok, ids_r3, "alarmclock 3 [loc=desk 1]")
    assert any(abs(float(r_adv[3, ti].item()) - 0.75) < 1e-5 for ti in h1_toks)
    assert all(float(r_adv[3, ti].item()) == 0.0 for ti in a2_toks if ti not in h1_toks), [float(r_adv[3, ti]) for ti in a2_toks]
    assert all(float(r_adv[3, ti].item()) == 0.0 for ti in a3_toks if ti not in a2_toks), [float(r_adv[3, ti]) for ti in a3_toks]

    # R4: Unverified `state=placed` on desk 1 -> penalized to -0.75!
    ids_r4 = rdp.batch["responses"][4, : int(rdp.batch["response_mask"][4].sum().item())].tolist()
    bad_pl_toks = _find_substr_tok_indices(tok, ids_r4, "alarmclock 1 [loc=desk 1, state=placed]")
    assert any(abs(float(r_adv[4, ti].item()) - (-0.75)) < 1e-5 for ti in bad_pl_toks)

    # R6: Verified `alarmclock 1 [loc=dresser 1, state=placed]` -> rewarded +0.75, while retained `alarmclock 2` is 0.0!
    ids_r6 = rdp.batch["responses"][6, : int(rdp.batch["response_mask"][6].sum().item())].tolist()
    ok_pl_toks = _find_substr_tok_indices(tok, ids_r6, "alarmclock 1 [loc=dresser 1, state=placed]")
    assert any(abs(float(r_adv[6, ti].item()) - 0.75) < 1e-5 for ti in ok_pl_toks)

    # R7: Bare `alarmclock 1 [loc=dresser 1]` without `state=placed` on winning traj (+1.0) -> zeroed to 0.0!
    ids_r7 = rdp.batch["responses"][7, : int(rdp.batch["response_mask"][7].sum().item())].tolist()
    bare_toks = _find_substr_tok_indices(tok, ids_r7, "alarmclock 1 [loc=dresser 1]")
    assert all(float(r_adv[7, ti].item()) == 0.0 for ti in bare_toks if tok.decode([ids_r7[ti]]).strip()), [
        (tok.decode([ids_r7[ti]]), float(r_adv[7, ti])) for ti in bare_toks
    ]

    # R8 & R9: `Entities: desklamp 1 [loc=desk 1]` gets +0.75, while `holding=desklamp 1` on winning traj (+1.0) is zeroed to 0.0!
    assert abs(float(r_adv[8].max().item()) - 0.75) < 1e-5
    ids_r9 = rdp.batch["responses"][9, : int(rdp.batch["response_mask"][9].sum().item())].tolist()
    for ti in _find_substr_tok_indices(tok, ids_r9, "desklamp 1"):
        assert float(r_adv[9, ti].item()) == 0.0, f"R9 holding=desklamp 1 not zeroed: {r_adv[9, ti]}"

    # R11: Partial omission -> `alarmclock 2 [loc=desk 1]` MUST be protected at 0.0 (no collateral -1.35 penalty!)
    ids_r11 = rdp.batch["responses"][11, : int(rdp.batch["response_mask"][11].sum().item())].tolist()
    r11_a2 = _find_substr_tok_indices(tok, ids_r11, "alarmclock 2 [loc=desk 1]")
    assert r11_a2 and all(float(r_adv[11, ti].item()) == 0.0 for ti in r11_a2), [
        float(r_adv[11, ti].item()) for ti in r11_a2
    ]

    # R13: Clearing unobserved hallucination `alarmclock 9 [loc=bed 1]` when taking `alarmclock 1` -> NEVER penalized (`-1.35`),
    # and `none` gets `+0.75` for cleanly clearing sole real `alarmclock 1`!
    ids_r13 = rdp.batch["responses"][13, : int(rdp.batch["response_mask"][13].sum().item())].tolist()
    r13_none = _find_substr_tok_indices(tok, ids_r13, "Entities: none")
    assert r13_none and all(float(r_adv[13, ti].item()) >= -0.60 - 1e-5 for ti in r13_none), [
        float(r_adv[13, ti].item()) for ti in r13_none
    ]
    assert abs(float(r_adv[13, r13_none[-1]].item()) - 0.75) < 1e-5, [
        float(r_adv[13, ti].item()) for ti in r13_none
    ]

    print("ALL 11 REPAIRED RETENTION / PLACED / DESKLAMP / HOT-DUAL-WRITE / PARSE UNIT TESTS PASSED!")

    # --- F-R Checked historical retention lifecycle tests ---
    goal_cool_apple = "Your task is to: put a cool apple in countertop."

    def _run_chk_case(rows: list[dict], fc_cfg: dict):
        dp = _build_batch(tok, rows)
        metrics = apply_fact_memory_credit(
            batch=dp,
            tokenizer=tok,
            fc_cfg=fc_cfg,
            memory_schema="v3_1",
        )
        assert metrics["fact_credit/act_adv_max_diff"] == 0.0
        return dp, metrics

    # C1: Default-off backward compatibility (`checked_retention_enable=False`)
    c_drop_row = [
        {
            "traj_uid": "chk_drop",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You are in a kitchen. On the shelf 1, you see nothing. On the shelf 2, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Start.</think><action>go to countertop 2</action>"
            ),
        },
        {
            "traj_uid": "chk_drop",
            "turn_idx": 1,
            "base_adv": 0.80,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at countertop 2. On the countertop 2, you see nothing.",
            "prev_memory": "Status: target=cool apple -> countertop; holding=none\nEntities: none\nChecked: shelf 1, shelf 2",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: countertop 2\n</memory>"
                "<think>Look next.</think><action>go to countertop 3</action>"
            ),
        },
    ]
    dp_off, m_off = _run_chk_case(
        c_drop_row,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": False},
    )
    ids_off = dp_off.batch["responses"][1, : int(dp_off.batch["response_mask"][1].sum().item())].tolist()
    ct2_off = _find_substr_tok_indices(tok, ids_off, "countertop 2")
    assert any(abs(float(dp_off.batch["advantages"][1, ti].item()) - (0.80 + 0.75)) < 1e-5 for ti in ct2_off), m_off

    # C2: Proper append on failing trajectory (`base_adv=-0.6`) -> retained protected (`0.0`), new appended (`+0.75`)
    c_append_row = [
        {
            "traj_uid": "chk_ok",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1\n</memory>"
                "<think>Start.</think><action>go to countertop 2</action>"
            ),
        },
        {
            "traj_uid": "chk_ok",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at countertop 2. On the countertop 2, you see nothing.",
            "prev_memory": "Status: target=cool apple -> countertop; holding=none\nEntities: none\nChecked: shelf 1",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1, countertop 2\n</memory>"
                "<think>Look next.</think><action>go to countertop 3</action>"
            ),
        },
    ]
    dp_ok, m_ok = _run_chk_case(
        c_append_row,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
    )
    ids_ok = dp_ok.batch["responses"][1, : int(dp_ok.batch["response_mask"][1].sum().item())].tolist()
    sh1_ok = _find_substr_tok_indices(tok, ids_ok, "shelf 1")
    ct2_ok = _find_substr_tok_indices(tok, ids_ok, "countertop 2")
    assert m_ok["fact_credit/n_chk_retain_protected"] >= 1.0 and m_ok["fact_credit/n_chk_pos"] == 2.0, m_ok
    assert m_ok["fact_credit/chk_co_retain_rate"] == 1.0, m_ok
    assert sh1_ok and all(float(dp_ok.batch["advantages"][1, ti].item()) == 0.0 for ti in sh1_ok if ti not in ct2_ok)
    assert any(abs(float(dp_ok.batch["advantages"][1, ti].item()) - 0.75) < 1e-5 for ti in ct2_ok)

    # C3: Partial omission (write `shelf 1, countertop 2`, drop `shelf 2`) under `skip_pos` on winning traj (`+0.80`)
    # Retained `shelf 1` keeps protection (`+0.80` untouched, ZERO collateral penalty); new `countertop 2` stays at raw GRPO `+0.80` (no `+0.75`).
    c_part_row = [
        {
            "traj_uid": "chk_part",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing. On the shelf 2, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Start.</think><action>go to countertop 2</action>"
            ),
        },
        {
            "traj_uid": "chk_part",
            "turn_idx": 1,
            "base_adv": 0.80,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at countertop 2. On the countertop 2, you see nothing.",
            "prev_memory": "Status: target=cool apple -> countertop; holding=none\nEntities: none\nChecked: shelf 1, shelf 2",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1, countertop 2\n</memory>"
                "<think>Look next.</think><action>go to countertop 3</action>"
            ),
        },
    ]
    dp_skip, m_skip = _run_chk_case(
        c_part_row,
        {
            "mode": "unified",
            "lambda_fact": 0.75,
            "max_abs_adv": 2.5,
            "checked_retention_enable": True,
            "checked_omit_new_mode": "skip_pos",
        },
    )
    ids_skip = dp_skip.batch["responses"][1, : int(dp_skip.batch["response_mask"][1].sum().item())].tolist()
    sh1_sk = _find_substr_tok_indices(tok, ids_skip, "shelf 1")
    ct2_sk = _find_substr_tok_indices(tok, ids_skip, "countertop 2")
    assert m_skip["fact_credit/n_chk_partial_omit"] == 1.0 and m_skip["fact_credit/n_chk_omit_gated"] == 1.0, m_skip
    assert m_skip["fact_credit/n_chk_pos"] == 0.0 and m_skip["fact_credit/chk_co_retain_rate"] == 0.0, m_skip
    assert sh1_sk and all(abs(float(dp_skip.batch["advantages"][1, ti].item()) - 0.80) < 1e-5 for ti in sh1_sk)
    assert ct2_sk and all(abs(float(dp_skip.batch["advantages"][1, ti].item()) - 0.80) < 1e-5 for ti in ct2_sk)

    # C4: Same partial omission under `zero` mode (`base_adv=+0.80`) -> `countertop 2` strictly zeroed (`0.0`), `shelf 1` untouched (`+0.80`)
    dp_zero, m_zero = _run_chk_case(
        c_part_row,
        {
            "mode": "unified",
            "lambda_fact": 0.75,
            "max_abs_adv": 2.5,
            "checked_retention_enable": True,
            "checked_omit_new_mode": "zero",
        },
    )
    ids_z = dp_zero.batch["responses"][1, : int(dp_zero.batch["response_mask"][1].sum().item())].tolist()
    sh1_z = _find_substr_tok_indices(tok, ids_z, "shelf 1")
    ct2_z = _find_substr_tok_indices(tok, ids_z, "countertop 2")
    assert m_zero["fact_credit/n_chk_omit_gated"] == 1.0, m_zero
    assert all(abs(float(dp_zero.batch["advantages"][1, ti].item()) - 0.80) < 1e-5 for ti in sh1_z if ti not in ct2_z)
    assert any(float(dp_zero.batch["advantages"][1, ti].item()) == 0.0 for ti in ct2_z if ti not in sh1_z)

    # C5: Total wipe to `Checked: none` (`base_adv=-0.60`) -> ONLY `none` penalized to `-1.35`, Status/Entities untouched at `-0.60`
    c_wipe_row = [
        {
            "traj_uid": "chk_wipe",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Start.</think><action>go to countertop 2</action>"
            ),
        },
        {
            "traj_uid": "chk_wipe",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at countertop 2. On the countertop 2, you see nothing.",
            "prev_memory": "Status: target=cool apple -> countertop; holding=none\nEntities: none\nChecked: shelf 1",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Look next.</think><action>go to countertop 3</action>"
            ),
        },
    ]
    dp_wipe, m_wipe = _run_chk_case(
        c_wipe_row,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
    )
    ids_w = dp_wipe.batch["responses"][1, : int(dp_wipe.batch["response_mask"][1].sum().item())].tolist()
    chk_none_w = _find_substr_tok_indices(tok, ids_w, "Checked: none")
    st_w = _find_substr_tok_indices(tok, ids_w, "Status: target=cool apple")
    assert m_wipe["fact_credit/n_chk_del_none_neg"] == 1.0, m_wipe
    assert any(abs(float(dp_wipe.batch["advantages"][1, ti].item()) - (-1.35)) < 1e-5 for ti in chk_none_w)
    assert st_w and all(abs(float(dp_wipe.batch["advantages"][1, ti].item()) - (-0.60)) < 1e-5 for ti in st_w)

    # C6: Capacity eviction at `checked_retention_cap=3` -> keeps 2 most recent + adds 1 new (`len == 3 >= cap`) -> NO omission gate, `+0.75`!
    c_cap_row = [
        {
            "traj_uid": "chk_cap",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing. On the shelf 2, you see nothing. On the countertop 1, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: none\n</memory>"
                "<think>Start.</think><action>go to cabinet 1</action>"
            ),
        },
        {
            "traj_uid": "chk_cap",
            "turn_idx": 1,
            "base_adv": -0.60,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at cabinet 1. On the cabinet 1, you see nothing.",
            "prev_memory": (
                "Status: target=cool apple -> countertop; holding=none\nEntities: none\n"
                "Checked: shelf 1, shelf 2, countertop 1"
            ),
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 2, countertop 1, cabinet 1\n</memory>"
                "<think>Look next.</think><action>go to cabinet 2</action>"
            ),
        },
    ]
    dp_cap, m_cap = _run_chk_case(
        c_cap_row,
        {
            "mode": "unified",
            "lambda_fact": 0.75,
            "max_abs_adv": 2.5,
            "checked_retention_enable": True,
            "checked_retention_cap": 3,
        },
    )
    assert m_cap["fact_credit/n_chk_partial_omit"] == 0.0 and m_cap["fact_credit/n_chk_omit_gated"] == 0.0, m_cap
    assert m_cap["fact_credit/n_chk_pos"] == 1.0 and m_cap["fact_credit/n_chk_retain_protected"] == 2.0, m_cap
    assert abs(float(dp_cap.batch["advantages"][1].max().item()) - 0.75) < 1e-5

    # C6: Frozen Checked blind spot (Codex reproducer): turn 0 inspects & writes shelf 1; turn 1 inspects shelf 2 and copies shelf 1 verbatim
    c_frozen_row = [
        {
            "traj_uid": "chk_frozen",
            "turn_idx": 0,
            "base_adv": 0.0,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1\n</memory>"
                "<think>Start.</think><action>go to shelf 2</action>"
            ),
        },
        {
            "traj_uid": "chk_frozen",
            "turn_idx": 1,
            "base_adv": -0.40,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "You arrive at shelf 2. On the shelf 2, you see nothing.",
            "prev_memory": "Status: target=cool apple -> countertop; holding=none\nEntities: none\nChecked: shelf 1",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1\n</memory>"
                "<think>Keep copying.</think><action>go to countertop 2</action>"
            ),
        },
    ]
    _, m_frz = _run_chk_case(
        c_frozen_row,
        {"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
    )
    assert m_frz["fact_credit/n_chk_append_opps"] == 0.0, m_frz
    assert "fact_credit/chk_co_retain_rate" not in m_frz, m_frz
    assert m_frz["fact_credit/n_chk_new_opps"] == 2.0, m_frz
    assert m_frz["fact_credit/n_chk_new_written"] == 1.0, m_frz
    assert m_frz["fact_credit/n_chk_missed_new"] == 1.0, m_frz
    assert abs(m_frz["fact_credit/chk_append_recall"] - 0.5) < 1e-6, m_frz
    assert m_frz["fact_credit/n_chk_freeze_opps"] == 1.0, m_frz
    assert m_frz["fact_credit/n_chk_frozen"] == 1.0, m_frz
    assert abs(m_frz["fact_credit/chk_freeze_rate"] - 1.0) < 1e-6, m_frz

    # C7: Clip-reversal counter (logging-only: advantages remain capped at +2.5 bit-exact!)
    c_clip_row = [
        {
            "traj_uid": "chk_clip_rev",
            "turn_idx": 0,
            "base_adv": 3.155,
            "prompt_text": goal_cool_apple,
            "anchor_obs": "On the shelf 1, you see nothing.",
            "prev_memory": "",
            "response": (
                "<memory>\nStatus: target=cool apple -> countertop; holding=none\n"
                "Entities: none\nChecked: shelf 1\n</memory>"
                "<think>Check shelf 1.</think><action>go to shelf 2</action>"
            ),
        },
    ]
    dp_clip = _build_batch(tok, c_clip_row)
    diag_clip: dict[str, torch.Tensor] = {}
    m_clip = apply_fact_memory_credit(
        dp_clip,
        tok,
        fc_cfg={"mode": "unified", "lambda_fact": 0.75, "max_abs_adv": 2.5, "checked_retention_enable": True},
        memory_schema="v3_1",
        diag_out=diag_clip,
    )
    ids_clip = dp_clip.batch["responses"][0, : int(dp_clip.batch["response_mask"][0].sum().item())].tolist()
    sh1_clip = _find_substr_tok_indices(tok, ids_clip, "shelf 1")
    assert sh1_clip and all(abs(float(dp_clip.batch["advantages"][0, ti].item()) - 2.5) < 1e-6 for ti in sh1_clip), m_clip
    assert m_clip["fact_credit/n_clip_rev_tokens"] > 0.0, m_clip
    assert m_clip["fact_credit/n_clip_rev_rows"] == 1.0, m_clip
    assert float(diag_clip["row_has_clip_rev"][0].item()) == 1.0, diag_clip
    assert float(diag_clip["row_delta_explicit"][0].item()) < 0.0, diag_clip
    assert float(diag_clip["row_delta_uncapped"][0].item()) > 0.0, diag_clip

    print("ALL 8 F-R CHECKED RETENTION & LOGGING-ONLY DIAGNOSTIC UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
