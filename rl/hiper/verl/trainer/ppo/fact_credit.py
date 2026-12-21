"""Verifiable observation-fact step-level credit (`L_fact`) for `<memory>` tokens.

Supports two modes:
- `mode="minimal"` (prototype Arm D): row-local `take` / `move` / `dual_write` slot supervision.
- `mode="unified"` (paper method Arm D_uni): single-parameter (`lambda_fact`) evidence-consistent
  slot update credit `Delta C_{t,j} = C(M_t, j; K_t) - C(M_{t-1}, j; K_t)` evaluated under current
  public observation facts `K_t = F_e(a_{<t}, o_{<=t})` across all observable state slots
  (`holding`, `entity.loc`, `entity.state`, `Checked`), with fixed original task goal extraction,
  clutter zeroing (`0.0`), line-local syntax error isolation, and per-trajectory novel-fact deduplication.

In both modes, `<think>` and `<action>` GRPO advantages are 100% untouched (`act_adv_max_diff == 0.0`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Any

import numpy as np
import torch

from agent_system.memory.self_memory import (
    _CHECKED_FORBIDDEN_WORDS,
    _V3_1_PLACE_ITEM_RE,
    _entity_matches_causal_goal,
    extract_memory_block,
    validate_memory_text,
)
from verl import DataProto
from verl.trainer.ppo.cmbc import (
    _char_spans_to_tok_mask,
    _parse_structured_mem_spans,
    _prefix_char_offsets,
    _split_delim_char_spans,
)
from verl.trainer.ppo.mem_branch import MAX_MEMORY_CHARS, find_memory_token_span

_TAKE_OK_RE = re.compile(
    r"You pick up the ([a-z0-9_ ]+?\d+)(?:\s+from(?:\s+the)?\s+([a-z0-9_ ]+?\d+))?\b",
    re.IGNORECASE,
)
_MOVE_OK_RE = re.compile(
    r"You (?:move|put) the ([a-z0-9_ ]+?\d+)\s+(?:to|in/on|on|in)(?:\s+the)?\s+([a-z0-9_ ]+?\d+)\b",
    re.IGNORECASE,
)
_CLEAN_OK_RE = re.compile(r"You clean the ([a-z0-9_ ]+?\d+)\s+using\b", re.IGNORECASE)
_HEAT_OK_RE = re.compile(r"You heat the ([a-z0-9_ ]+?\d+)\s+using\b", re.IGNORECASE)
_COOL_OK_RE = re.compile(r"You cool the ([a-z0-9_ ]+?\d+)\s+using\b", re.IGNORECASE)
_ON_IN_SEE_RE = re.compile(r"(?:On|In) the ([a-z0-9_ ]+?\d+),\s*you see ([^.]+)\.", re.IGNORECASE)
_OPEN_IN_IT_RE = re.compile(
    r"The ([a-z0-9_ ]+?\d+) is open\.\s*In it,\s*you see ([^.]+)\.",
    re.IGNORECASE,
)
_NORMAL_IN_IT_RE = re.compile(
    r"This is a [a-z0-9_ ]+? ([a-z0-9_ ]+?\d+)\.\s*In it,\s*you see ([^.]+)\.",
    re.IGNORECASE,
)
_CLOSED_RE = re.compile(r"The ([a-z0-9_ ]+?\d+) is closed\.", re.IGNORECASE)
_ITEM_IN_LIST_RE = re.compile(r"\b(?:a|an)\s+([a-z0-9_]+(?:\s+[a-z0-9_]+)*?\s+\d+)\b", re.IGNORECASE)
_TASK_IN_TEXT_RE = re.compile(r"Your task is to:\s*([^\n]+)", re.IGNORECASE)

_EMPTY_HELD = frozenset({"", "none", "nothing", "empty", "n/a"})
_STATE_SYNONYMS = {
    "clean": "clean",
    "cleaned": "clean",
    "hot": "hot",
    "heated": "hot",
    "warm": "hot",
    "cool": "cool",
    "cooled": "cool",
    "cold": "cool",
    "placed": "placed",
    "delivered": "placed",
    "done": "placed",
}


def _norm_ws(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def canonical_transform_state(raw_state: str) -> str:
    s = _norm_ws(raw_state)
    return _STATE_SYNONYMS.get(s, s)


def parse_held_entity_and_state(raw_val: str) -> tuple[str, str]:
    """Parse `holding=` value into `(canonical_entity_or_none, canonical_transform_state)`.

    Examples:
      `'apple 1 [state=cleaned]'` -> `('apple 1', 'clean')`
      `'hot mug 2'` -> `('mug 2', 'hot')`
      `'none'` -> `('none', '')`
    """
    raw = (raw_val or "").strip()
    state = ""
    m_br = re.search(r"\[([^\[\]]+)\]", raw)
    if m_br:
        for part in m_br.group(1).split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if _norm_ws(k) in ("state", "status", "cond", "condition"):
                    st = canonical_transform_state(v)
                    if st in ("clean", "hot", "cool"):
                        state = st
    base = _norm_ws(re.sub(r"\[.*$", "", raw).strip())
    if base in _EMPTY_HELD:
        return "none", ""
    m_adj = re.match(r"^(clean|cleaned|hot|heated|warm|cool|cooled|cold)\s+([a-z0-9_ ]+?\d+)$", base)
    if m_adj:
        if not state:
            state = canonical_transform_state(m_adj.group(1))
        return _norm_ws(m_adj.group(2)), state
    return base, state


def canonical_held_entity(raw_val: str) -> str:
    ent, _ = parse_held_entity_and_state(raw_val)
    return ent


def extract_fixed_goal_text(prompt_text: str, obs_text: str = "") -> str:
    """Extract immutable task instruction from prompt/initial obs (immune to model `target=` edits)."""
    for src in (prompt_text or "", obs_text or ""):
        m = _TASK_IN_TEXT_RE.search(src)
        if m:
            return m.group(1).strip()
    return ""


def extract_goal_required_transform(goal_text: str) -> str:
    """Return canonical goal-required transform (`'clean'`, `'hot'`, `'cool'`, or `''`) from fixed goal text."""
    words = set(re.findall(r"[a-z0-9_]+", (goal_text or "").lower()))
    if words & {"clean", "cleaned", "wash", "rinse"}:
        return "clean"
    if words & {"hot", "heat", "heated", "warm"}:
        return "hot"
    if words & {"cool", "cooled", "cold", "chill"}:
        return "cool"
    return ""


def parse_structured_goal(goal_text: str) -> dict[str, Any]:
    """Parse immutable goal text into `(manip, dest, is_look, is_two, req_tr)` without conflating tools/receptacles."""
    g = " ".join((goal_text or "").strip().lower().rstrip(".").split())
    req_tr = extract_goal_required_transform(g)
    words = set(re.findall(r"[a-z0-9_]+", g))
    is_two = bool(words & {"two", "2"})
    if not g:
        return {"manip": "", "dest": "", "is_look": False, "is_two": False, "req_tr": ""}

    m_look = re.match(
        r"^(?:look at|examine)\s+(?:(?:the|a|an|some)\s+)?([a-z0-9_ ]+?)\s+(?:under|with)\s+(?:(?:the|a|an)\s+)?([a-z0-9_ ]+)$",
        g,
    )
    if m_look:
        return {
            "manip": m_look.group(1).strip(),
            "dest": m_look.group(2).strip(),
            "is_look": True,
            "is_two": False,
            "req_tr": "",
        }

    for pat in (
        r"^(?:clean|wash|rinse|heat|warm|cool|chill)\s+(?:(?:the|a|an|some|two|2)\s+)?([a-z0-9_ ]+?)\s+and\s+(?:put|place|move)\s+(?:it|them)\s+(?:in|on|to|in/on)\s+(?:(?:the|a|an)\s+)?([a-z0-9_ ]+)$",
        r"^find\s+(?:(?:the|a|an|some|two|2)\s+)?(?:(?:clean|cleaned|hot|heated|warm|cool|cooled|cold)\s+)?([a-z0-9_ ]+?)\s+and\s+(?:put|place|move)\s+(?:it|them)\s+(?:in|on|to|in/on)\s+(?:(?:the|a|an)\s+)?([a-z0-9_ ]+)$",
        r"^(?:put|place|move)\s+(?:(?:the|a|an|some|two|2)\s+)?(?:(?:clean|cleaned|hot|heated|warm|cool|cooled|cold)\s+)?([a-z0-9_ ]+?)\s+(?:in|on|to|in/on)\s+(?:(?:the|a|an)\s+)?([a-z0-9_ ]+)$",
    ):
        mm = re.match(pat, g)
        if mm:
            return {
                "manip": mm.group(1).strip(),
                "dest": mm.group(2).strip(),
                "is_look": False,
                "is_two": is_two,
                "req_tr": req_tr,
            }

    return {"manip": "", "dest": "", "is_look": False, "is_two": is_two, "req_tr": req_tr}


def entity_matches_manip_target(ent_name: str, goal_spec: dict[str, Any], raw_goal_text: str) -> bool:
    """True iff `ent_name` is the manipulated target object (excludes `desklamp` / destination receptacles)."""
    if not raw_goal_text:
        return True
    if goal_spec.get("manip"):
        return _entity_matches_causal_goal(ent_name, goal_spec["manip"])
    return _entity_matches_causal_goal(ent_name, raw_goal_text)


def entity_allowed_in_entities_slot(ent_name: str, goal_spec: dict[str, Any], raw_goal_text: str) -> bool:
    """True iff `ent_name` belongs in `Entities:` (manipulated target object, OR `Look` light tool e.g. `desklamp 1`)."""
    if not raw_goal_text:
        return True
    if entity_matches_manip_target(ent_name, goal_spec, raw_goal_text):
        return True
    if goal_spec.get("is_look") and goal_spec.get("dest"):
        return _entity_matches_causal_goal(ent_name, goal_spec["dest"])
    return False


def place_matches_goal_destination(loc_name: str, goal_spec: dict[str, Any]) -> bool:
    """True iff `loc_name` is an instance of the goal placement receptacle (excludes `Look` lamps)."""
    if not loc_name or goal_spec.get("is_look") or not goal_spec.get("dest"):
        return False
    return _entity_matches_causal_goal(loc_name, goal_spec["dest"])


def _parse_v3_1_fact_spans(mem_full_text: str) -> dict[str, Any] | None:
    """Extract character spans of `Status:`, `Entities:`, and `Checked:` slots."""
    parsed = _parse_structured_mem_spans(mem_full_text)
    if parsed is None:
        return None
    lines = parsed["lines"]
    if [ln["header"] for ln in lines] != ["status", "entities", "checked"]:
        return None

    st_line = lines[0]
    target_val = ""
    holding_raw = ""
    holding_canon = ""
    holding_state = ""
    holding_val_span: tuple[int, int] | None = None
    for it in _split_delim_char_spans(st_line["body"], st_line["body_s"], ";"):
        txt = it["text"]
        eq = txt.find("=")
        if eq == -1:
            continue
        k_norm = _norm_ws(txt[:eq])
        vs = it["s"] + eq + 1
        while vs < it["e"] and mem_full_text[vs].isspace():
            vs += 1
        val_txt = mem_full_text[vs : it["e"]]
        if k_norm == "target" and not target_val:
            target_val = val_txt.strip()
        elif k_norm in ("holding", "held") and holding_val_span is None:
            holding_raw = val_txt.strip()
            holding_canon, holding_state = parse_held_entity_and_state(holding_raw)
            holding_val_span = (vs, it["e"])

    if holding_val_span is None:
        return None

    ent_line = lines[1]
    ent_body_norm = _norm_ws(ent_line["body"])
    ent_is_none = ent_body_norm in _EMPTY_HELD
    ent_none_span = (ent_line["body_s"], ent_line["body_e"]) if ent_is_none else None
    ent_entries: list[dict[str, Any]] = []
    if not ent_is_none:
        for it in _split_delim_char_spans(ent_line["body"], ent_line["body_s"], ";"):
            txt = it["text"]
            m_ent = re.match(r"^(.*?)\[(.*)\]\s*$", txt)
            eloc = ""
            estate = ""
            malformed = m_ent is None
            if m_ent:
                ename = _norm_ws(m_ent.group(1))
                for ap in m_ent.group(2).split(","):
                    if "=" not in ap:
                        malformed = True
                        continue
                    ak, av = ap.split("=", 1)
                    ak_n = _norm_ws(ak)
                    av_n = _norm_ws(av)
                    if ak_n in ("loc", "location", "at", "in", "on", "pos", "position"):
                        eloc = av_n
                    elif ak_n in ("state", "status", "cond", "condition"):
                        estate = canonical_transform_state(av_n)
                if not eloc or eloc in _EMPTY_HELD or "?" in eloc:
                    malformed = True
            else:
                ename = _norm_ws(txt)
            ent_entries.append(
                {
                    "name": ename,
                    "loc": eloc,
                    "state": estate,
                    "malformed": malformed,
                    "s": it["s"],
                    "e": it["e"],
                    "rem_s": it["rem_s"],
                    "rem_e": it["rem_e"],
                }
            )

    chk_line = lines[2]
    chk_body = chk_line["body"]
    chk_body_norm = _norm_ws(chk_body)
    chk_is_none = chk_body_norm in _EMPTY_HELD
    chk_none_span = (chk_line["body_s"], chk_line["body_e"]) if chk_is_none else None
    chk_has_bad_delim = (not chk_is_none) and any(ch in chk_body for ch in (";", ":", "[", "]"))
    chk_entries: list[dict[str, Any]] = []
    if not chk_is_none and not chk_has_bad_delim:
        for it in _split_delim_char_spans(chk_body, chk_line["body_s"], ","):
            pname = _norm_ws(it["text"])
            toks = pname.split()
            bad_item = (
                (not pname)
                or (pname in _EMPTY_HELD)
                or (not _V3_1_PLACE_ITEM_RE.match(pname))
                or len(toks) > 4
                or any(t in _CHECKED_FORBIDDEN_WORDS for t in toks)
            )
            chk_entries.append(
                {
                    "place": pname,
                    "malformed": bad_item,
                    "s": it["s"],
                    "e": it["e"],
                    "rem_s": it["rem_s"],
                    "rem_e": it["rem_e"],
                }
            )

    return {
        "lines": lines,
        "target_val": target_val,
        "holding_raw": holding_raw,
        "holding_canon": holding_canon,
        "holding_state": holding_state,
        "holding_val_span": holding_val_span,
        "ent_is_none": ent_is_none,
        "ent_none_span": ent_none_span,
        "ent_body_span": (ent_line["body_s"], ent_line["body_e"]),
        "ent_entries": ent_entries,
        "chk_is_none": chk_is_none,
        "chk_none_span": chk_none_span,
        "chk_has_bad_delim": chk_has_bad_delim,
        "chk_body_span": (chk_line["body_s"], chk_line["body_e"]),
        "chk_entries": chk_entries,
    }


def _extract_prev_state(prev_mem_text: str, schema: str) -> tuple[bool, str, set[str]]:
    """Return `(prev_valid, prev_holding_canon, prev_entity_names)` from `prev_memory`."""
    raw = (prev_mem_text or "").strip()
    if not raw:
        return True, "none", set()
    ok, _ = validate_memory_text(raw, schema=schema, is_initial_step=False)
    spans = _parse_v3_1_fact_spans(raw)
    if spans is None:
        return False, "", set()
    ent_names = {e["name"] for e in spans["ent_entries"] if e["name"]}
    return ok, spans["holding_canon"], ent_names


def _extract_prev_structured_state(prev_mem_text: str, schema: str) -> dict[str, Any]:
    raw = (prev_mem_text or "").strip()
    if not raw:
        return {
            "valid": True,
            "holding_canon": "none",
            "holding_state": "",
            "ent_map": {},
            "checked_set": set(),
            "checked_list": [],
        }
    ok, _ = validate_memory_text(raw, schema=schema, is_initial_step=False)
    spans = _parse_v3_1_fact_spans(raw)
    if spans is None:
        return {
            "valid": False,
            "holding_canon": "",
            "holding_state": "",
            "ent_map": {},
            "checked_set": set(),
            "checked_list": [],
        }
    ent_map = {e["name"]: (e["loc"], e["state"]) for e in spans["ent_entries"] if e["name"] and not e["malformed"]}
    chk_list: list[str] = []
    chk_set: set[str] = set()
    for c in spans["chk_entries"]:
        pl = c["place"]
        if pl and not c["malformed"] and pl not in chk_set:
            chk_set.add(pl)
            chk_list.append(pl)
    return {
        "valid": ok,
        "holding_canon": spans["holding_canon"],
        "holding_state": spans["holding_state"],
        "ent_map": ent_map,
        "checked_set": chk_set,
        "checked_list": chk_list,
    }


def _update_alfworld_public_facts(
    k_state: dict[str, Any],
    obs_text: str,
    orig_goal_text: str,
    goal_spec: dict[str, Any] | None = None,
    is_turn_zero: bool = False,
) -> dict[str, Any]:
    """Update trajectory public observation fact store `K_t = F_alfworld(a_{<t}, o_{<=t})`."""
    if is_turn_zero and k_state["holding"] == "unknown":
        k_state["holding"] = "none"
    gspec = goal_spec if goal_spec is not None else parse_structured_goal(orig_goal_text)

    events: dict[str, Any] = {
        "taken_obj": "",
        "moved_obj": "",
        "moved_loc": "",
        "transformed_obj": "",
        "transformed_state": "",
    }
    obs = obs_text or ""

    m_take = _TAKE_OK_RE.search(obs)
    if m_take:
        obj = _norm_ws(m_take.group(1))
        k_state["holding"] = obj
        k_state["obj_loc"][obj] = "held"
        k_state["delivered_objs"].discard(obj)
        events["taken_obj"] = obj

    m_move = _MOVE_OK_RE.search(obs)
    if m_move:
        obj = _norm_ws(m_move.group(1))
        loc = _norm_ws(m_move.group(2))
        k_state["holding"] = "none"
        if loc:
            k_state["obj_loc"][obj] = loc
            req_tr = gspec.get("req_tr", "")
            tr_ok = (not req_tr) or (req_tr in k_state["obj_states"].get(obj, set()))
            if (
                orig_goal_text
                and entity_matches_manip_target(obj, gspec, orig_goal_text)
                and place_matches_goal_destination(loc, gspec)
                and tr_ok
            ):
                k_state["delivered_objs"].add(obj)
            else:
                k_state["delivered_objs"].discard(obj)
        events["moved_obj"] = obj
        events["moved_loc"] = loc

    for pat, st_val in ((_CLEAN_OK_RE, "clean"), (_HEAT_OK_RE, "hot"), (_COOL_OK_RE, "cool")):
        m_tr = pat.search(obs)
        if m_tr:
            obj = _norm_ws(m_tr.group(1))
            st_set = k_state["obj_states"].setdefault(obj, set())
            if st_val == "hot":
                st_set.discard("cool")
            elif st_val == "cool":
                st_set.discard("hot")
            st_set.add(st_val)
            events["transformed_obj"] = obj
            events["transformed_state"] = st_val

    for pat in (_ON_IN_SEE_RE, _OPEN_IN_IT_RE, _NORMAL_IN_IT_RE):
        for m_see in pat.finditer(obs):
            loc = _norm_ws(m_see.group(1))
            items_str = m_see.group(2)
            if not loc:
                continue
            k_state["inspected_locs"].add(loc)
            k_state["uninspected_closed_locs"].discard(loc)
            seen_items = [_norm_ws(x) for x in _ITEM_IN_LIST_RE.findall(items_str)]
            has_goal_item = False
            for it in seen_items:
                if not it:
                    continue
                if k_state["obj_loc"].get(it) != "held":
                    k_state["obj_loc"][it] = loc
                if orig_goal_text and entity_allowed_in_entities_slot(it, gspec, orig_goal_text):
                    has_goal_item = True
            if not has_goal_item:
                k_state["empty_for_goal_locs"].add(loc)
            else:
                k_state["empty_for_goal_locs"].discard(loc)

    for m_cl in _CLOSED_RE.finditer(obs):
        cloc = _norm_ws(m_cl.group(1))
        if cloc and cloc not in k_state["inspected_locs"]:
            k_state["uninspected_closed_locs"].add(cloc)

    return events


def apply_unified_fact_memory_credit(
    batch: DataProto,
    tokenizer: Any,
    lambda_fact: float = 0.75,
    max_abs_adv: float = 2.5,
    memory_schema: str = "v3_1",
    checked_retention_enable: bool = False,
    checked_retention_cap: int = 12,
    checked_omit_new_mode: str = "skip_pos",
    diag_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Paper-ready unified single-parameter (`lambda_fact`) evidence-consistent `<memory>` credit.

    Evaluates `Delta C_{t,j} = C(M_t, j; K_t) - C(M_{t-1}, j; K_t)` under current public facts `K_t`
    with ONE shared hyperparameter `lambda_fact`, fixed original prompt goal text, `0.0` clutter
    neutralization, line-local syntax isolation, and per-trajectory novel-fact deduplication.
    """
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch.keys()
        else attention_mask[:, -l_resp:]
    )

    nt = batch.non_tensor_batch
    copy_arr = nt.get("is_adjust_copy", None)
    obs_arr = nt.get("anchor_obs", None)
    prev_mem_arr = nt.get("prev_memory", None)
    prompt_arr = nt.get("prompt_text", None)
    traj_uid_arr = nt.get("traj_uid", None)
    turn_idx_arr = nt.get("turn_idx", None)

    lam = max(0.0, float(lambda_fact))
    cap_mag = max(0.5, float(max_abs_adv))

    # Group non-copy rows by trajectory ordered by turn_idx so K_t accumulates along public history
    traj_groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[idx]):
            continue
        t_uid = str(traj_uid_arr[idx]) if traj_uid_arr is not None else f"row_{idx}"
        t_pos = int(turn_idx_arr[idx]) if turn_idx_arr is not None else 0
        traj_groups[t_uid].append((t_pos, idx))

    n_rows_scanned = 0
    n_hold_pos = 0
    n_hold_neg = 0
    n_dual_write_neg = 0
    n_state_pos = 0
    n_state_neg = 0
    n_ent_pos = 0
    n_ent_neg = 0
    n_retain_protected = 0
    n_retain_del_neg = 0
    n_retain_partial_omit = 0
    n_chk_pos = 0
    n_chk_neg = 0
    n_chk_retain_protected = 0
    n_chk_del_none_neg = 0
    n_chk_partial_omit = 0
    n_chk_omit_gated = 0
    n_chk_append_opps = 0
    n_chk_append_co_retained = 0
    n_chk_new_opps = 0
    n_chk_new_written = 0
    n_chk_missed_new = 0
    n_chk_freeze_opps = 0
    n_chk_frozen = 0
    n_clip_rev_tokens = 0
    n_clip_rev_rows = 0
    row_delta_explicit = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_delta_prot = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_delta_uncapped = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_has_clip_rev = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    n_clutter_zeroed = 0
    chk_cap = max(1, int(checked_retention_cap))
    chk_omit_mode = str(checked_omit_new_mode or "skip_pos").lower()
    if chk_omit_mode not in ("skip_pos", "zero"):
        raise ValueError(f"Unknown checked_omit_new_mode: {checked_omit_new_mode!r}")
    n_malformed_blocked = 0
    n_err_tokens = 0
    n_pos_tokens = 0
    n_zero_tokens = 0
    n_prot_tokens = 0
    grpo_mem_abs_sum = 0.0
    aux_mem_abs_sum = 0.0
    act_adv_max_diff = 0.0

    for t_uid, turn_rows in traj_groups.items():
        turn_rows.sort(key=lambda x: x[0])

        # Resolve immutable task description once per trajectory from fixed prompt/initial obs
        orig_goal_text = ""
        for _tp, r_i in turn_rows:
            pt = str(prompt_arr[r_i] or "") if prompt_arr is not None else ""
            ot = str(obs_arr[r_i] or "") if obs_arr is not None else ""
            orig_goal_text = extract_fixed_goal_text(pt, ot)
            if orig_goal_text:
                break

        goal_spec = parse_structured_goal(orig_goal_text)
        req_tr = goal_spec["req_tr"]

        k_state: dict[str, Any] = {
            "holding": "unknown",
            "obj_loc": {},
            "obj_states": {},
            "delivered_objs": set(),
            "inspected_locs": set(),
            "empty_for_goal_locs": set(),
            "uninspected_closed_locs": set(),
        }
        novel_facts: set[tuple[str, str]] = set()
        prev_turn_num: int | None = None

        for turn_num, idx in turn_rows:
            if prev_turn_num is not None and turn_num != prev_turn_num + 1:
                # Non-contiguous turn gap: keep monotonic set knowledge, mark unobserved holding unknown
                k_state["holding"] = "unknown"
            prev_turn_num = turn_num

            obs_text = str(obs_arr[idx] or "") if obs_arr is not None else ""
            prev_mem_text = str(prev_mem_arr[idx] or "") if prev_mem_arr is not None else ""
            prev_st = _extract_prev_structured_state(prev_mem_text, memory_schema)

            # Seed holding baseline from valid prev_memory if a turn gap occurred earlier
            if k_state["holding"] == "unknown" and prev_st["valid"] and prev_st["holding_canon"]:
                k_state["holding"] = prev_st["holding_canon"]

            prev_empty_for_goal = set(k_state["empty_for_goal_locs"])
            events = _update_alfworld_public_facts(
                k_state=k_state,
                obs_text=obs_text,
                orig_goal_text=orig_goal_text,
                goal_spec=goal_spec,
                is_turn_zero=(turn_num == 0 or not prev_mem_text.strip()),
            )

            row_rmask = resp_mask[idx] > 0
            valid_len = int(row_rmask.sum().item())
            if valid_len <= 0:
                continue

            n_rows_scanned += 1
            orig_row_adv = advantages[idx].detach().clone()

            resp_ids = responses[idx, :valid_len].tolist()
            span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
            if span is None:
                continue
            s_idx = max(0, min(int(span[0]), valid_len))
            e_idx = max(s_idx, min(int(span[1]), valid_len))
            if e_idx <= s_idx:
                continue

            mem_ids = responses[idx, s_idx:e_idx].tolist()
            mem_full_text, pref_lens = _prefix_char_offsets(mem_ids, tokenizer)
            n_mem_tok = len(mem_ids)
            for rel_t in range(n_mem_tok):
                pos_t = s_idx + rel_t
                if bool(row_rmask[pos_t]):
                    grpo_mem_abs_sum += abs(float(orig_row_adv[pos_t].item()))

            inner_mem, has_tags = extract_memory_block(mem_full_text, max_chars=MAX_MEMORY_CHARS)
            cand_inner = inner_mem if (has_tags and inner_mem) else mem_full_text.strip()
            mem_ok, _mem_err = validate_memory_text(
                cand_inner,
                schema=memory_schema,
                is_initial_step=False,
            )
            fact_spans = _parse_v3_1_fact_spans(mem_full_text)

            if fact_spans is None:
                if not mem_ok:
                    n_malformed_blocked += 1
                    row_had_clip_rev = False
                    for rel_t in range(n_mem_tok):
                        pos_t = s_idx + rel_t
                        if bool(row_rmask[pos_t]):
                            cur_a = float(advantages[idx, pos_t].item())
                            uncapped = min(cur_a, 0.0) - lam
                            new_a = max(-cap_mag, min(cap_mag, uncapped))
                            advantages[idx, pos_t] = new_a
                            n_err_tokens += 1
                            if new_a > cur_a + 1e-8:
                                n_clip_rev_tokens += 1
                                row_had_clip_rev = True
                            if row_delta_explicit is not None:
                                row_delta_explicit[idx] += new_a - cur_a
                                row_delta_uncapped[idx] += uncapped - cur_a
                            aux_mem_abs_sum += abs(float(advantages[idx, pos_t].item()) - float(orig_row_adv[pos_t].item()))
                    if row_had_clip_rev:
                        n_clip_rev_rows += 1
                        if row_has_clip_rev is not None:
                            row_has_clip_rev[idx] = 1.0
                continue

            neg_spans: list[tuple[int, int]] = []
            pos_spans: list[tuple[int, int]] = []
            zero_spans: list[tuple[int, int]] = []
            prot_spans: list[tuple[int, int]] = []

            h_canon = fact_spans["holding_canon"]
            h_state = fact_spans["holding_state"]
            h_span = fact_spans["holding_val_span"]
            ent_entries = fact_spans["ent_entries"]
            chk_entries = fact_spans["chk_entries"]

            # 1. Entities slot verification: dual-write, clutter, location, verified `placed`, retention & deletion
            has_dual_write = False
            seen_ent_names: set[str] = set()
            valid_cur_ent_names: set[str] = set()
            cur_ent_states: dict[str, str] = {}
            for ent in ent_entries:
                ename = ent["name"]
                eloc = ent["loc"]
                estate = ent["state"]
                if ename and not ent["malformed"]:
                    cur_ent_states[ename] = estate
                is_dual = (
                    (h_canon != "none" and ename == h_canon)
                    or (k_state["holding"] not in ("unknown", "none") and ename == k_state["holding"])
                    or (k_state["obj_loc"].get(ename) == "held")
                )
                is_dup_ent = bool(ename and ename in seen_ent_names)
                if ename:
                    seen_ent_names.add(ename)
                is_clutter_ent = bool(
                    orig_goal_text and ename and not entity_allowed_in_entities_slot(ename, goal_spec, orig_goal_text)
                )
                known_loc = k_state["obj_loc"].get(ename, "")
                is_wrong_loc = bool(known_loc and known_loc != "held" and eloc and eloc != known_loc)
                is_delivered_obj = ename in k_state["delivered_objs"]
                known_sts = k_state["obj_states"].get(ename, set())
                if estate == "placed":
                    is_bad_state = not is_delivered_obj
                else:
                    is_bad_state = bool(estate and estate not in known_sts)
                is_irrel_ent_state = bool(estate and estate != "placed" and req_tr != estate and orig_goal_text)
                # Bare `[loc=dest]` without `[state=placed]` on a delivered item disguises it as an undelivered target
                is_ambig_bare_deliv = bool(is_delivered_obj and goal_spec.get("is_two") and estate != "placed")

                if ent["malformed"] or is_dual or is_dup_ent or is_wrong_loc or is_bad_state:
                    neg_spans.append((ent["rem_s"], ent["rem_e"]))
                    if is_dual:
                        has_dual_write = True
                        n_dual_write_neg += 1
                    elif is_bad_state:
                        n_state_neg += 1
                    else:
                        n_ent_neg += 1
                elif is_clutter_ent or is_irrel_ent_state or is_ambig_bare_deliv:
                    # Factually consistent but non-goal or bare-delivered without `state=placed` -> 0.0 neutral
                    if not is_clutter_ent and ename:
                        valid_cur_ent_names.add(ename)
                    zero_spans.append((ent["rem_s"], ent["rem_e"]))
                    n_clutter_zeroed += 1
                else:
                    if ename:
                        valid_cur_ent_names.add(ename)
                    prev_pair = prev_st["ent_map"].get(ename)
                    if mem_ok and ename and known_loc == eloc and prev_pair != (eloc, estate):
                        # C(M_t, ent; K_t) == +1 and M_{t-1} lacked this verified fact (Delta C > 0)
                        fkey = ("ent", f"{ename}@{eloc}:{estate}")
                        if fkey not in novel_facts:
                            novel_facts.add(fkey)
                            pos_spans.append((ent["s"], ent["e"]))
                            if estate and prev_pair is not None and prev_pair[0] == eloc and prev_pair[1] != estate:
                                n_state_pos += 1
                            else:
                                n_ent_pos += 1
                    elif mem_ok and ename and prev_pair == (eloc, estate) and bool(known_loc) and known_loc == eloc:
                        # Delta C == 0 (+1 -> +1): protect public-evidence-backed retained target fact from negative episode blame!
                        prot_spans.append((ent["s"], ent["e"]))
                        n_retain_protected += 1

            # Check unlawful deletion of still-needed unheld public-observed target entities from `prev_st["ent_map"]`
            required_retained: set[str] = set()
            for p_name, (p_loc, p_st) in prev_st["ent_map"].items():
                if not p_name:
                    continue
                if orig_goal_text and not entity_allowed_in_entities_slot(p_name, goal_spec, orig_goal_text):
                    continue
                if p_name == h_canon or p_name == k_state["holding"] or k_state["obj_loc"].get(p_name) == "held":
                    continue
                if p_name in k_state["delivered_objs"] or p_st == "placed":
                    continue
                k_loc_p = k_state["obj_loc"].get(p_name, "")
                if (not k_loc_p) or (k_loc_p != p_loc):
                    continue
                required_retained.add(p_name)

            missing_retained = required_retained - valid_cur_ent_names
            if missing_retained:
                if fact_spans["ent_is_none"] and fact_spans["ent_none_span"]:
                    # Total wipe (`Entities: none`) -> penalize `none` only; never collaterally penalize valid kept items
                    neg_spans.append(fact_spans["ent_none_span"])
                    n_retain_del_neg += len(missing_retained)
                else:
                    # Partial omission: preserved items keep their `prot_spans` protection without collateral line-wide blame
                    n_retain_partial_omit += len(missing_retained)

            # 2. Status `holding=` + transform `[state=...]` verification
            gt_hold = k_state["holding"]
            if gt_hold != "unknown":
                is_goal_hold = bool(
                    h_canon != "none" and entity_matches_manip_target(h_canon, goal_spec, orig_goal_text)
                )
                known_hold_sts = k_state["obj_states"].get(h_canon, set()) if h_canon != "none" else set()
                hallucinated_hold_st = bool(h_canon != "none" and h_state and h_state not in known_hold_sts)
                omitted_req_tr = bool(
                    h_canon != "none"
                    and is_goal_hold
                    and (
                        (req_tr and (req_tr in known_hold_sts) and h_state != req_tr and cur_ent_states.get(h_canon) != req_tr)
                        or (
                            not orig_goal_text
                            and events["transformed_obj"] == h_canon
                            and h_state != events["transformed_state"]
                            and cur_ent_states.get(h_canon) != events["transformed_state"]
                        )
                    )
                )
                irrel_hold_st = bool(
                    h_canon != "none" and h_state and (h_state in known_hold_sts) and orig_goal_text and req_tr != h_state
                )
                if h_canon != gt_hold:
                    neg_spans.append(h_span)
                    n_hold_neg += 1
                elif hallucinated_hold_st or omitted_req_tr:
                    neg_spans.append(h_span)
                    n_state_neg += 1
                elif h_canon != "none":
                    if (not is_goal_hold) or irrel_hold_st:
                        # Strictly zero advantage on non-target clutter or non-goal side transform (prevents free-ride!)
                        zero_spans.append(h_span)
                        n_clutter_zeroed += 1
                    elif mem_ok and not has_dual_write:
                        state_just_updated = bool(
                            h_state and (h_state in known_hold_sts) and prev_st["holding_state"] != h_state
                        )
                        hold_just_updated = prev_st["holding_canon"] != h_canon
                        if hold_just_updated or state_just_updated:
                            fkey = ("hold", f"{h_canon}:{h_state}")
                            if fkey not in novel_facts:
                                novel_facts.add(fkey)
                                pos_spans.append(h_span)
                                # Reward `Entities: none` ONLY when `h_canon` was the SOLE entity and NO other target entity needed retention!
                                if (
                                    h_canon in prev_st["ent_map"]
                                    and not required_retained
                                    and not missing_retained
                                    and fact_spans["ent_is_none"]
                                    and fact_spans["ent_none_span"]
                                ):
                                    pos_spans.append(fact_spans["ent_none_span"])
                                if state_just_updated and not hold_just_updated:
                                    n_state_pos += 1
                                else:
                                    n_hold_pos += 1
                else:
                    # gt_hold == "none" and h_canon == "none"
                    if prev_st["holding_canon"] not in ("", "none") or events["moved_obj"]:
                        dropped_obj = events["moved_obj"] or prev_st["holding_canon"]
                        is_goal_drop = bool(
                            dropped_obj and entity_matches_manip_target(dropped_obj, goal_spec, orig_goal_text)
                        )
                        if not is_goal_drop:
                            zero_spans.append(h_span)
                            n_clutter_zeroed += 1
                        elif mem_ok:
                            fkey = ("drop_goal", dropped_obj)
                            if fkey not in novel_facts:
                                novel_facts.add(fkey)
                                pos_spans.append(h_span)
                                n_hold_pos += 1

            # 3. Checked: line-local verification + optional F-R historical retention lifecycle credit
            prev_valid_chk_ordered = [
                p for p in prev_st["checked_list"] if p in k_state["empty_for_goal_locs"]
            ]
            newly_empty_for_append = (k_state["empty_for_goal_locs"] - prev_empty_for_goal) - prev_st["checked_set"]
            valid_cur_chk_set: set[str] = set()
            if fact_spans["chk_has_bad_delim"]:
                neg_spans.append(fact_spans["chk_body_span"])
                n_chk_neg += 1
            else:
                seen_places_cur: set[str] = set()
                new_valid_chk_candidates: list[tuple[dict[str, Any], str]] = []
                for chk in chk_entries:
                    pname = chk["place"]
                    is_dup_chk = bool(pname and pname in seen_places_cur)
                    if pname:
                        seen_places_cur.add(pname)
                    is_closed_uninsp = pname in k_state["uninspected_closed_locs"]
                    is_closed_new_insert = is_closed_uninsp and (pname not in prev_st["checked_set"])
                    if chk["malformed"] or is_dup_chk or is_closed_new_insert:
                        neg_spans.append((chk["rem_s"], chk["rem_e"]))
                        n_chk_neg += 1
                    elif is_closed_uninsp:
                        # Carried-over uninspected place (Delta C == 0 on append-only Checked): zero free-ride, no carry-over wipeout
                        zero_spans.append((chk["rem_s"], chk["rem_e"]))
                        n_clutter_zeroed += 1
                    elif pname in k_state["empty_for_goal_locs"]:
                        valid_cur_chk_set.add(pname)
                        if pname in prev_st["checked_set"]:
                            if checked_retention_enable and mem_ok:
                                # Delta C == 0 (+1 -> +1): protect retained verified-empty place from negative episode blame
                                prot_spans.append((chk["s"], chk["e"]))
                                n_chk_retain_protected += 1
                        elif mem_ok:
                            new_valid_chk_candidates.append((chk, pname))

                if prev_valid_chk_ordered and len(valid_cur_chk_set) < chk_cap:
                    required_chk = set(prev_valid_chk_ordered[-chk_cap:])
                    missing_chk = required_chk - valid_cur_chk_set
                else:
                    missing_chk = set()

                if prev_valid_chk_ordered and new_valid_chk_candidates:
                    n_chk_append_opps += 1
                    if not missing_chk:
                        n_chk_append_co_retained += 1

                if not checked_retention_enable:
                    for chk, pname in new_valid_chk_candidates:
                        fkey = ("chk", pname)
                        if fkey not in novel_facts:
                            novel_facts.add(fkey)
                            pos_spans.append((chk["s"], chk["e"]))
                            n_chk_pos += 1
                else:
                    if missing_chk:
                        if fact_spans["chk_is_none"] and fact_spans["chk_none_span"]:
                            # Total wipe of valid Checked to `none` -> penalize ONLY `none` token(s)
                            neg_spans.append(fact_spans["chk_none_span"])
                            n_chk_del_none_neg += len(missing_chk)
                        else:
                            # Partial omission / write-new-drop-old: retained items keep `prot_spans` (zero collateral damage),
                            # while new items do NOT receive extra `+lam` Fact bonus (skip_pos preserves raw GRPO; zero sets 0.0).
                            n_chk_partial_omit += len(missing_chk)
                            for chk, _pname in new_valid_chk_candidates:
                                n_chk_omit_gated += 1
                                if chk_omit_mode == "zero":
                                    zero_spans.append((chk["s"], chk["e"]))
                    else:
                        for chk, pname in new_valid_chk_candidates:
                            fkey = ("chk", pname)
                            if fkey not in novel_facts:
                                novel_facts.add(fkey)
                                pos_spans.append((chk["s"], chk["e"]))
                                n_chk_pos += 1

            if newly_empty_for_append and len(prev_valid_chk_ordered) < chk_cap:
                written_new = newly_empty_for_append & valid_cur_chk_set
                n_chk_new_opps += len(newly_empty_for_append)
                n_chk_new_written += len(written_new)
                n_chk_missed_new += len(newly_empty_for_append) - len(written_new)
                if prev_valid_chk_ordered:
                    n_chk_freeze_opps += 1
                    if (not written_new) and (valid_cur_chk_set == set(prev_valid_chk_ordered)):
                        n_chk_frozen += 1

            neg_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, neg_spans)
            pos_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, pos_spans)
            zero_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, zero_spans)
            prot_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, prot_spans)

            row_had_clip_rev = False
            if (not mem_ok) and (not any(neg_mask)):
                # Only line-0 Status syntax errors (e.g. missing target=) reach here; isolate to Status line!
                n_malformed_blocked += 1
                st_l = fact_spans["lines"][0]
                st_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, [(st_l["line_s"], st_l["line_e"])])
                for rel_t in range(n_mem_tok):
                    pos_t = s_idx + rel_t
                    if bool(row_rmask[pos_t]) and st_mask[rel_t]:
                        cur_a = float(advantages[idx, pos_t].item())
                        uncapped = min(cur_a, 0.0) - lam
                        new_a = max(-cap_mag, min(cap_mag, uncapped))
                        advantages[idx, pos_t] = new_a
                        n_err_tokens += 1
                        if new_a > cur_a + 1e-8:
                            n_clip_rev_tokens += 1
                            row_had_clip_rev = True
                        if row_delta_explicit is not None:
                            row_delta_explicit[idx] += new_a - cur_a
                            row_delta_uncapped[idx] += uncapped - cur_a
            else:
                for rel_t in range(n_mem_tok):
                    pos_t = s_idx + rel_t
                    if not bool(row_rmask[pos_t]):
                        continue
                    cur_a = float(advantages[idx, pos_t].item())
                    if neg_mask[rel_t]:
                        uncapped = min(cur_a, 0.0) - lam
                        new_a = max(-cap_mag, min(cap_mag, uncapped))
                        advantages[idx, pos_t] = new_a
                        n_err_tokens += 1
                        if new_a > cur_a + 1e-8:
                            n_clip_rev_tokens += 1
                            row_had_clip_rev = True
                        if row_delta_explicit is not None:
                            row_delta_explicit[idx] += new_a - cur_a
                            row_delta_uncapped[idx] += uncapped - cur_a
                    elif zero_mask[rel_t]:
                        new_a = 0.0
                        advantages[idx, pos_t] = new_a
                        n_zero_tokens += 1
                        if row_delta_explicit is not None:
                            row_delta_explicit[idx] += new_a - cur_a
                            row_delta_uncapped[idx] += new_a - cur_a
                    elif pos_mask[rel_t]:
                        uncapped = max(cur_a, 0.0) + lam
                        new_a = max(-cap_mag, min(cap_mag, uncapped))
                        advantages[idx, pos_t] = new_a
                        n_pos_tokens += 1
                        if new_a < cur_a - 1e-8:
                            n_clip_rev_tokens += 1
                            row_had_clip_rev = True
                        if row_delta_explicit is not None:
                            row_delta_explicit[idx] += new_a - cur_a
                            row_delta_uncapped[idx] += uncapped - cur_a
                    elif prot_mask[rel_t]:
                        new_a = max(cur_a, 0.0)
                        advantages[idx, pos_t] = new_a
                        n_prot_tokens += 1
                        if row_delta_prot is not None:
                            row_delta_prot[idx] += new_a - cur_a
                            row_delta_uncapped[idx] += new_a - cur_a
            if row_had_clip_rev:
                n_clip_rev_rows += 1
                if row_has_clip_rev is not None:
                    row_has_clip_rev[idx] = 1.0

            for rel_t in range(n_mem_tok):
                pos_t = s_idx + rel_t
                if bool(row_rmask[pos_t]):
                    aux_mem_abs_sum += abs(float(advantages[idx, pos_t].item()) - float(orig_row_adv[pos_t].item()))

            if s_idx > 0:
                d_pre = float((advantages[idx, :s_idx] - orig_row_adv[:s_idx]).abs().max().item())
                act_adv_max_diff = max(act_adv_max_diff, d_pre)
            if e_idx < l_resp:
                d_post = float((advantages[idx, e_idx:] - orig_row_adv[e_idx:]).abs().max().item())
                act_adv_max_diff = max(act_adv_max_diff, d_post)

    assert act_adv_max_diff == 0.0, f"Unified L_fact leaked outside <memory> span: max_diff={act_adv_max_diff}"

    if diag_out is not None:
        diag_out["row_delta_explicit"] = row_delta_explicit
        diag_out["row_delta_prot"] = row_delta_prot
        diag_out["row_delta_uncapped"] = row_delta_uncapped
        diag_out["row_has_clip_rev"] = row_has_clip_rev

    out: dict[str, float] = {
        "fact_credit/n_rows_scanned": float(n_rows_scanned),
        "fact_credit/n_hold_pos": float(n_hold_pos),
        "fact_credit/n_hold_neg": float(n_hold_neg),
        "fact_credit/n_dual_write_penalized": float(n_dual_write_neg),
        "fact_credit/n_state_pos": float(n_state_pos),
        "fact_credit/n_state_neg": float(n_state_neg),
        "fact_credit/n_ent_pos": float(n_ent_pos),
        "fact_credit/n_ent_neg": float(n_ent_neg),
        "fact_credit/n_retain_protected": float(n_retain_protected),
        "fact_credit/n_retain_del_neg": float(n_retain_del_neg),
        "fact_credit/n_retain_partial_omit": float(n_retain_partial_omit),
        "fact_credit/n_chk_pos": float(n_chk_pos),
        "fact_credit/n_chk_neg": float(n_chk_neg),
        "fact_credit/n_chk_retain_protected": float(n_chk_retain_protected),
        "fact_credit/n_chk_del_none_neg": float(n_chk_del_none_neg),
        "fact_credit/n_chk_partial_omit": float(n_chk_partial_omit),
        "fact_credit/n_chk_omit_gated": float(n_chk_omit_gated),
        "fact_credit/n_chk_append_opps": float(n_chk_append_opps),
        "fact_credit/n_chk_new_opps": float(n_chk_new_opps),
        "fact_credit/n_chk_new_written": float(n_chk_new_written),
        "fact_credit/n_chk_missed_new": float(n_chk_missed_new),
        "fact_credit/n_chk_freeze_opps": float(n_chk_freeze_opps),
        "fact_credit/n_chk_frozen": float(n_chk_frozen),
        "fact_credit/n_clip_rev_tokens": float(n_clip_rev_tokens),
        "fact_credit/n_clip_rev_rows": float(n_clip_rev_rows),
        "fact_credit/n_clutter_zeroed": float(n_clutter_zeroed),
        "fact_credit/n_malformed_blocked": float(n_malformed_blocked),
        "fact_credit/n_err_tokens": float(n_err_tokens),
        "fact_credit/n_pos_tokens": float(n_pos_tokens),
        "fact_credit/n_zero_tokens": float(n_zero_tokens),
        "fact_credit/n_prot_tokens": float(n_prot_tokens),
        "fact_credit/grpo_mem_abs_sum": float(grpo_mem_abs_sum),
        "fact_credit/aux_mem_abs_sum": float(aux_mem_abs_sum),
        "fact_credit/aux_to_grpo_abs_ratio": float(aux_mem_abs_sum / max(1e-8, grpo_mem_abs_sum)),
        "fact_credit/act_adv_max_diff": float(act_adv_max_diff),
    }
    if n_chk_append_opps > 0:
        out["fact_credit/chk_co_retain_rate"] = float(n_chk_append_co_retained / n_chk_append_opps)
    if n_chk_new_opps > 0:
        out["fact_credit/chk_append_recall"] = float(n_chk_new_written / n_chk_new_opps)
    if n_chk_freeze_opps > 0:
        out["fact_credit/chk_freeze_rate"] = float(n_chk_frozen / n_chk_freeze_opps)
    return out


def apply_minimal_fact_memory_credit(
    batch: DataProto,
    tokenizer: Any,
    pos_adv: float = 0.75,
    neg_adv: float = 1.0,
    max_abs_adv: float = 2.5,
    max_move_pos_per_traj: int = 2,
    memory_schema: str = "v3_1",
) -> dict[str, float]:
    """Prototype Arm D minimal `<memory>` slot credit (`take`/`move`/`dual_write`)."""
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch.keys()
        else attention_mask[:, -l_resp:]
    )

    nt = batch.non_tensor_batch
    copy_arr = nt.get("is_adjust_copy", None)
    obs_arr = nt.get("anchor_obs", None)
    prev_mem_arr = nt.get("prev_memory", None)
    traj_uid_arr = nt.get("traj_uid", None)

    pos_mag = max(0.0, float(pos_adv))
    neg_mag = max(0.0, float(neg_adv))
    cap_mag = max(0.5, float(max_abs_adv))

    n_rows_scanned = 0
    n_dual_write_penalized = 0
    n_take_wrong_holding = 0
    n_move_stale_penalized = 0
    n_spontaneous_hold_err = 0
    n_malformed_blocked = 0
    n_take_verified_pos = 0
    n_take_clutter_neutralized = 0
    n_move_verified_pos = 0
    n_err_tokens = 0
    n_pos_tokens = 0
    n_neutralized_tokens = 0
    act_adv_max_diff = 0.0

    traj_move_pos_cnt: Counter[str] = Counter()

    for idx in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[idx]):
            continue
        row_rmask = resp_mask[idx] > 0
        valid_len = int(row_rmask.sum().item())
        if valid_len <= 0:
            continue

        n_rows_scanned += 1
        orig_row_adv = advantages[idx].detach().clone()

        resp_ids = responses[idx, :valid_len].tolist()
        span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
        if span is None:
            continue
        s_idx = max(0, min(int(span[0]), valid_len))
        e_idx = max(s_idx, min(int(span[1]), valid_len))
        if e_idx <= s_idx:
            continue

        mem_ids = responses[idx, s_idx:e_idx].tolist()
        mem_full_text, pref_lens = _prefix_char_offsets(mem_ids, tokenizer)
        n_mem_tok = len(mem_ids)

        inner_mem, has_tags = extract_memory_block(mem_full_text, max_chars=MAX_MEMORY_CHARS)
        cand_inner = inner_mem if (has_tags and inner_mem) else mem_full_text.strip()
        mem_ok, _mem_err = validate_memory_text(cand_inner, schema=memory_schema, is_initial_step=False)
        fact_spans = _parse_v3_1_fact_spans(mem_full_text)

        obs_text = str(obs_arr[idx] or "") if obs_arr is not None else ""
        prev_mem_text = str(prev_mem_arr[idx] or "") if prev_mem_arr is not None else ""
        t_uid = str(traj_uid_arr[idx]) if traj_uid_arr is not None else f"row_{idx}"

        m_take = _TAKE_OK_RE.search(obs_text)
        m_move = _MOVE_OK_RE.search(obs_text)
        taken_obj = _norm_ws(m_take.group(1)) if m_take else ""
        moved_obj = _norm_ws(m_move.group(1)) if m_move else ""

        if fact_spans is None:
            if not mem_ok:
                n_malformed_blocked += 1
                for rel_t in range(n_mem_tok):
                    pos_t = s_idx + rel_t
                    if bool(row_rmask[pos_t]):
                        cur_a = float(advantages[idx, pos_t].item())
                        new_a = max(-cap_mag, min(cap_mag, min(cur_a, 0.0) - 0.25 * neg_mag))
                        advantages[idx, pos_t] = new_a
                        n_err_tokens += 1
            continue

        err_char_spans: list[tuple[int, int]] = []
        pos_full_char_spans: list[tuple[int, int]] = []
        pos_half_char_spans: list[tuple[int, int]] = []
        neut_char_spans: list[tuple[int, int]] = []

        h_canon = fact_spans["holding_canon"]
        h_span = fact_spans["holding_val_span"]
        target_val = fact_spans["target_val"]
        ent_entries = fact_spans["ent_entries"]
        prev_ok, prev_h_canon, prev_ent_names = _extract_prev_state(prev_mem_text, memory_schema)

        has_dual_write = False
        for ent in ent_entries:
            if (h_canon != "none" and ent["name"] == h_canon) or (taken_obj and ent["name"] == taken_obj):
                err_char_spans.append((ent["rem_s"], ent["rem_e"]))
                has_dual_write = True
        if has_dual_write:
            n_dual_write_penalized += 1

        if taken_obj:
            if h_canon != taken_obj:
                err_char_spans.append(h_span)
                n_take_wrong_holding += 1
            elif mem_ok and not has_dual_write:
                is_goal_obj = _entity_matches_causal_goal(taken_obj, target_val)
                if is_goal_obj:
                    pos_full_char_spans.append(h_span)
                    if prev_ent_names == {taken_obj} and fact_spans["ent_is_none"] and fact_spans["ent_none_span"]:
                        pos_full_char_spans.append(fact_spans["ent_none_span"])
                    n_take_verified_pos += 1
                else:
                    neut_char_spans.append(h_span)
                    n_take_clutter_neutralized += 1
        elif moved_obj:
            if h_canon != "none":
                err_char_spans.append(h_span)
                n_move_stale_penalized += 1
            elif mem_ok:
                is_goal_obj = _entity_matches_causal_goal(moved_obj, target_val)
                if is_goal_obj and traj_move_pos_cnt[t_uid] < int(max_move_pos_per_traj):
                    pos_half_char_spans.append(h_span)
                    traj_move_pos_cnt[t_uid] += 1
                    n_move_verified_pos += 1
                elif prev_h_canon not in ("", "none"):
                    neut_char_spans.append(h_span)
        else:
            if prev_ok and prev_h_canon and h_canon != prev_h_canon:
                err_char_spans.append(h_span)
                n_spontaneous_hold_err += 1

        err_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, err_char_spans)
        pos_full_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, pos_full_char_spans)
        pos_half_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, pos_half_char_spans)
        neut_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, neut_char_spans)

        if (not mem_ok) and (not any(err_mask)):
            n_malformed_blocked += 1
            for rel_t in range(n_mem_tok):
                pos_t = s_idx + rel_t
                if bool(row_rmask[pos_t]):
                    cur_a = float(advantages[idx, pos_t].item())
                    new_a = max(-cap_mag, min(cap_mag, min(cur_a, 0.0) - 0.25 * neg_mag))
                    advantages[idx, pos_t] = new_a
                    n_err_tokens += 1
        else:
            for rel_t in range(n_mem_tok):
                pos_t = s_idx + rel_t
                if not bool(row_rmask[pos_t]):
                    continue
                cur_a = float(advantages[idx, pos_t].item())
                if err_mask[rel_t]:
                    new_a = max(-cap_mag, min(cap_mag, min(cur_a, 0.0) - neg_mag))
                    advantages[idx, pos_t] = new_a
                    n_err_tokens += 1
                elif pos_full_mask[rel_t]:
                    new_a = max(-cap_mag, min(cap_mag, max(cur_a, 0.0) + pos_mag))
                    advantages[idx, pos_t] = new_a
                    n_pos_tokens += 1
                elif pos_half_mask[rel_t]:
                    new_a = max(-cap_mag, min(cap_mag, max(cur_a, 0.0) + 0.5 * pos_mag))
                    advantages[idx, pos_t] = new_a
                    n_pos_tokens += 1
                elif neut_mask[rel_t]:
                    advantages[idx, pos_t] = max(cur_a, 0.0)
                    n_neutralized_tokens += 1

        if s_idx > 0:
            d_pre = float((advantages[idx, :s_idx] - orig_row_adv[:s_idx]).abs().max().item())
            act_adv_max_diff = max(act_adv_max_diff, d_pre)
        if e_idx < l_resp:
            d_post = float((advantages[idx, e_idx:] - orig_row_adv[e_idx:]).abs().max().item())
            act_adv_max_diff = max(act_adv_max_diff, d_post)

    assert act_adv_max_diff == 0.0, f"L_fact leaked outside <memory> span: max_diff={act_adv_max_diff}"

    return {
        "fact_credit/n_rows_scanned": float(n_rows_scanned),
        "fact_credit/n_dual_write_penalized": float(n_dual_write_penalized),
        "fact_credit/n_take_wrong_holding": float(n_take_wrong_holding),
        "fact_credit/n_move_stale_penalized": float(n_move_stale_penalized),
        "fact_credit/n_spontaneous_hold_err": float(n_spontaneous_hold_err),
        "fact_credit/n_malformed_blocked": float(n_malformed_blocked),
        "fact_credit/n_take_verified_pos": float(n_take_verified_pos),
        "fact_credit/n_take_clutter_neutralized": float(n_take_clutter_neutralized),
        "fact_credit/n_move_verified_pos": float(n_move_verified_pos),
        "fact_credit/n_err_tokens": float(n_err_tokens),
        "fact_credit/n_pos_tokens": float(n_pos_tokens),
        "fact_credit/n_neutralized_tokens": float(n_neutralized_tokens),
        "fact_credit/act_adv_max_diff": float(act_adv_max_diff),
    }


def apply_fact_memory_credit(
    batch: DataProto,
    tokenizer: Any,
    fc_cfg: Any,
    memory_schema: str = "v3_1",
    env_name: str = "",
    diag_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Dispatch `fact_credit` by environment (`WebShop` vs `ALFWorld`) and `mode` (`'unified'` vs `'minimal'`)."""
    if "webshop" in str(env_name or "").lower() or str(memory_schema or "").lower() == "webshop_v3_1":
        from verl.trainer.ppo.webshop_credit import apply_webshop_fact_memory_credit

        return apply_webshop_fact_memory_credit(batch=batch, tokenizer=tokenizer, fc_cfg=fc_cfg, diag_out=diag_out)
    mode = str(fc_cfg.get("mode", "minimal") or "minimal").lower()
    if mode == "unified":
        return apply_unified_fact_memory_credit(
            batch=batch,
            tokenizer=tokenizer,
            lambda_fact=float(fc_cfg.get("lambda_fact", 0.75)),
            max_abs_adv=float(fc_cfg.get("max_abs_adv", 2.5)),
            memory_schema=memory_schema,
            checked_retention_enable=bool(fc_cfg.get("checked_retention_enable", False)),
            checked_retention_cap=int(fc_cfg.get("checked_retention_cap", 12)),
            checked_omit_new_mode=str(fc_cfg.get("checked_omit_new_mode", "skip_pos")),
            diag_out=diag_out,
        )
    if mode == "minimal":
        return apply_minimal_fact_memory_credit(
            batch=batch,
            tokenizer=tokenizer,
            pos_adv=float(fc_cfg.get("pos_adv", 0.75)),
            neg_adv=float(fc_cfg.get("neg_adv", 1.0)),
            max_abs_adv=float(fc_cfg.get("max_abs_adv", 2.5)),
            max_move_pos_per_traj=int(fc_cfg.get("max_move_pos_per_traj", 2)),
            memory_schema=memory_schema,
        )
    raise ValueError(f"Unknown fact_credit.mode: {mode!r}")
