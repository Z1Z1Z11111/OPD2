"""WebShop zero-Oracle public-observation fact store & `F-RE` dual-channel credit assignment.

Keeps the core `F-RE` credit-assignment equations 100% invariant with ALFWorld:
- Channel 1 (`<memory>`, `act_adv_max_diff == 0.0`):
  * Truthful state tracking (`Status: item=..., selected=...`), including truthfully recording
    wrong clicked options while penalizing hallucinations / stale state after leaving an item page.
  * Viable candidate tracking (`Entities: asin [price=...]`) for non-disqualified candidates.
  * Disqualified item history (`Checked: asin1, asin2`) with `F-R` retention protection (`max(A_GRPO, 0)`)
    and omit gating (`skip_pos`).
- Channel 2 (`<think>` + `<action>`, `mem_adv_max_diff == 0.0`):
  * Zero-Oracle conjunctive viable-item milestone potential `Phi_webshop(K_t, G) in [0, 1]`:
    no reward for ordinary search results, plain item entry, or `M=0` items; progress `c_t / (M + 1)`
    only when `M >= 1`, item-page `p_high <= price_upper`, and all `M` required `goal_options`
    are available on the current item page (`G_opts <= page_options`), reaching `1.0` iff `step_won`.
  * Post-normalization de-freeriding (`mask_empty_revisit_pos_prog`) on zero-new-ASIN duplicate/synonym
    searches and revisits to hard-disqualified `Checked` items (while allowing comparison returns to
    viable `Entities` candidates).
  * Zero-progress (`Phi_hwm == 0`) bounded information-gain exploration fallback (`explore_enable`)
    rewarding genuinely new product discovery (`new_result_asins` or first-time item inspection),
    active even on `std_g == 0` all-fail groups.
"""
from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

import numpy as np
import torch

from agent_system.memory.self_memory import (
    EMPTY_WEBSHOP_V3_1_MEMORY,
    extract_memory_block,
    validate_webshop_v3_1_memory,
)
from verl import DataProto
from verl.trainer.ppo.cmbc import (
    _char_spans_to_tok_mask,
    _parse_structured_mem_spans,
    _prefix_char_offsets,
    _split_delim_char_spans,
)
from verl.trainer.ppo.mem_branch import MAX_MEMORY_CHARS, find_memory_token_span

_WS_ASIN_EXACT_RE = re.compile(r"^b[a-z0-9]{9}$", re.IGNORECASE)
_WS_CLICK_RE = re.compile(r"^click\[(.*)\]$", re.IGNORECASE | re.DOTALL)
_WS_SEARCH_RE = re.compile(r"^search\[(.*)\]$", re.IGNORECASE | re.DOTALL)
_ACTION_TAG_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)

_PRICE_GOAL_RE = re.compile(
    r",\s*and\s+price\s+lower\s+than\s+(\d+(?:\.\d+)?)\s+dollars\s*\.?\s*$",
    re.IGNORECASE,
)
_TASK_PROMPT_RE = re.compile(r"Your task is to:\s*([^\n]+)", re.IGNORECASE)
_INS_OBS_RE = re.compile(
    r"Instruction:\s*(?:\[SEP\]\s*)?(.*?)(?:\s*\[SEP\]\s*(?:Search|Back to Search)|$)",
    re.IGNORECASE | re.DOTALL,
)
_PRICE_RANGE_VAL_RE = re.compile(r"\$(\d+(?:\.\d+)?)(?:\s*(?:to|-)\s*\$?(\d+(?:\.\d+)?))?", re.IGNORECASE)
_RESULT_BLOCK_RE = re.compile(
    r"\[SEP\]\s*(B[A-Z0-9]{9})\s*\[SEP\]\s*([^\[\]]*?)\s*\[SEP\]\s*(\$\d+(?:\.\d+)?(?:\s+to\s+\$\d+(?:\.\d+)?)?)",
    re.IGNORECASE,
)
_ADMISSIBLE_CLICK_RE = re.compile(r"'click\[([^\[\]']+)\]'", re.IGNORECASE)

_KNOWN_OPTION_HEADERS = frozenset(
    {
        "color",
        "fit type",
        "flavor",
        "flavor name",
        "item shape",
        "number of items",
        "pattern name",
        "scent",
        "size",
        "style",
    }
)
_NAV_CLICKABLES = frozenset(
    {
        "search",
        "back to search",
        "< prev",
        "next >",
        "description",
        "features",
        "reviews",
        "attributes",
        "buy now",
    }
)
_EMPTY_TOKENS = frozenset({"", "none", "nothing", "empty", "n/a"})


def _norm_ws(text: str) -> str:
    return " ".join((text or "").replace("\xa0", " ").strip().lower().split())


def extract_webshop_goal_text(prompt_text: str, obs_text: str = "") -> str:
    """Extract immutable shopping instruction from prompt or observation."""
    if obs_text:
        m_o = _INS_OBS_RE.search(obs_text)
        if m_o and m_o.group(1).strip():
            return " ".join(m_o.group(1).replace("\xa0", " ").strip().split())
    if prompt_text:
        m_p = _TASK_PROMPT_RE.search(prompt_text)
        if m_p and m_p.group(1).strip():
            return " ".join(m_p.group(1).replace("\xa0", " ").strip().split())
        m_po = _INS_OBS_RE.search(prompt_text)
        if m_po and m_po.group(1).strip():
            return " ".join(m_po.group(1).replace("\xa0", " ").strip().split())
    return ""


def parse_webshop_public_goal(goal_text: str) -> dict[str, Any]:
    """Parse public shopping instruction into `(price_upper, goal_options, target_summary)` (zero Oracle)."""
    clean = " ".join((goal_text or "").replace("\xa0", " ").strip().split())
    s = clean
    price_upper = 1000000.0
    has_budget = False
    m_pr = _PRICE_GOAL_RE.search(s)
    if m_pr:
        price_upper = float(m_pr.group(1))
        has_budget = True
        s = s[: m_pr.start()].strip()

    goal_options: dict[str, str] = {}
    base_desc = s
    idxs = [m.start() for m in re.finditer(r"\s+with\s+", s, flags=re.IGNORECASE)]
    for pos in reversed(idxs):
        tail = s[pos + 6 :].strip()
        parts = re.split(r",\s*and\s+", tail, flags=re.IGNORECASE)
        cand: dict[str, str] = {}
        ok = True
        for pt in parts:
            if ":" not in pt:
                ok = False
                break
            k, v = pt.split(":", 1)
            k_n = _norm_ws(k)
            v_n = _norm_ws(v)
            if not k_n or not v_n or " with " in f" {k_n} " or len(k_n) > 30:
                ok = False
                break
            cand[k_n] = v_n
        if ok and cand:
            goal_options = cand
            base_desc = s[:pos].strip()
            break

    base_short = re.sub(
        r"^(?:i am looking for|i need|i want|find me|can you find me|please find me|show me)\s+",
        "",
        base_desc,
        flags=re.IGNORECASE,
    ).strip(" .,")
    if len(base_short) > 64:
        base_short = base_short[:64].rsplit(" ", 1)[0]
    summary_parts = [base_short or "product"]
    if goal_options:
        summary_parts.append(", ".join(f"{k}:{v}" for k, v in goal_options.items()))
    if has_budget:
        summary_parts.append(f"<${price_upper:.2f}")
    return {
        "raw_goal": clean,
        "price_upper": float(price_upper),
        "has_budget": has_budget,
        "goal_options": goal_options,
        "target_summary": " | ".join(summary_parts),
    }


def _parse_price_bounds(price_str: str) -> tuple[float, float] | None:
    m = _PRICE_RANGE_VAL_RE.search(price_str or "")
    if m is None:
        return None
    p1 = float(m.group(1))
    p2 = float(m.group(2)) if m.group(2) is not None else p1
    return (min(p1, p2), max(p1, p2))


def _format_price_tag(p_low: float, p_high: float) -> str:
    if abs(p_high - p_low) <= 1e-6:
        return f"${p_low:.2f}"
    return f"${p_low:.2f}-${p_high:.2f}"


def _classify_budget(p_low: float, p_high: float, price_upper: float) -> str:
    """Return `'ok'` (`p_high <= budget`), `'over'` (`p_low > budget`), or `'ambiguous'` (straddling range)."""
    if p_high <= price_upper + 1e-6:
        return "ok"
    if p_low > price_upper + 1e-6:
        return "over"
    return "ambiguous"


def _extract_clickable_options_from_prompt(prompt_text: str) -> set[str]:
    opts: set[str] = set()
    for m in _ADMISSIBLE_CLICK_RE.finditer(prompt_text or ""):
        val = _norm_ws(m.group(1))
        if val and val not in _NAV_CLICKABLES and not _WS_ASIN_EXACT_RE.match(val):
            opts.add(val)
    return opts


def _parse_item_page_obs(obs_text: str, prompt_text: str = "") -> dict[str, Any]:
    """Parse item page `[SEP]` tokens into `(p_low, p_high, opt_to_group, all_opt_values)`."""
    raw_parts = [p.strip() for p in (obs_text or "").split("[SEP]")]
    norm_parts = [_norm_ws(p) for p in raw_parts]

    prev_idx = -1
    price_idx = -1
    p_bounds: tuple[float, float] | None = None
    for i, np_i in enumerate(norm_parts):
        if np_i == "< prev" and prev_idx == -1:
            prev_idx = i
        elif np_i.startswith("price:") and price_idx == -1:
            price_idx = i
            p_bounds = _parse_price_bounds(raw_parts[i])

    prompt_opts = _extract_clickable_options_from_prompt(prompt_text)
    opt_to_group: dict[str, str] = {}
    if prev_idx != -1 and price_idx != -1 and price_idx > prev_idx + 1:
        # `price_idx - 1` is always Product Title in `item_page.html`
        option_tokens = norm_parts[prev_idx + 1 : price_idx - 1]
        cur_group = "option"
        for tok in option_tokens:
            if not tok:
                continue
            is_header = (
                (tok in _KNOWN_OPTION_HEADERS and tok not in prompt_opts)
                if prompt_opts
                else (tok in _KNOWN_OPTION_HEADERS)
            )
            if is_header:
                cur_group = tok
            else:
                opt_to_group[tok] = cur_group

    for po in prompt_opts:
        if po not in opt_to_group:
            opt_to_group[po] = "option"

    return {
        "price_bounds": p_bounds,
        "opt_to_group": opt_to_group,
        "all_opt_values": set(opt_to_group.keys()),
    }


def new_webshop_public_fact_store() -> dict[str, Any]:
    return {
        "page_type": "search",
        "current_asin": "",
        "current_price_bounds": None,
        "page_opt_to_group": {},
        "page_opt_values": set(),
        "selected_options": {},  # group -> norm_opt_val
        "seen_items": {},  # asin -> (p_low, p_high)
        "all_seen_result_asins": set(),
        "seen_queries": set(),
        "inspected_item_asins": set(),
        "left_inspected_asins": set(),
        "hard_disqualified_asins": set(),  # p_low > budget OR (inspected & missing required goal_options)
        "viable_inspected_asins": set(),  # inspected & p_high <= budget & all required goal_options present
        "viable_result_asins": set(),  # seen on results with p_high <= budget and not hard_disqualified
        "inspected_subpages": set(),  # (asin, subpage_name)
    }


def _finalize_leaving_item(k_state: dict[str, Any]) -> str:
    prev_asin = str(k_state.get("current_asin", "") or "")
    if prev_asin:
        k_state["left_inspected_asins"].add(prev_asin)
    k_state["current_asin"] = ""
    k_state["current_price_bounds"] = None
    k_state["page_opt_to_group"] = {}
    k_state["page_opt_values"] = set()
    k_state["selected_options"] = {}
    return prev_asin


def update_webshop_public_facts(
    k_state: dict[str, Any],
    obs_text: str,
    executed_action: str,
    goal_spec: dict[str, Any],
    prompt_text: str = "",
    is_turn_zero: bool = False,
) -> dict[str, Any]:
    """Update WebShop public fact store `K_t = F_webshop(a_{<t}, o_{<=t})` from public obs + action."""
    obs = obs_text or ""
    obs_low = obs.lower()
    act_norm = _norm_ws(executed_action)
    price_upper = float(goal_spec.get("price_upper", 1000000.0))
    req_opt_vals = {_norm_ws(v) for v in (goal_spec.get("goal_options") or {}).values() if _norm_ws(v)}

    events: dict[str, Any] = {
        "left_asin": "",
        "entered_asin": "",
        "is_first_item_inspect": False,
        "is_first_subpage_inspect": False,
        "newly_selected_opt": "",
        "option_state_changed": False,
        "new_result_asins": set(),
        "is_duplicate_or_zero_gain_search": False,
        "is_disqualified_item_revisit": False,
    }

    m_search = _WS_SEARCH_RE.match(act_norm)
    m_click = _WS_CLICK_RE.match(act_norm)
    click_arg = _norm_ws(m_click.group(1)) if m_click else ""

    if is_turn_zero:
        k_state["page_type"] = "search"
        return events

    # 1) Done page
    if "thank you for shopping" in obs_low or "your score" in obs_low:
        k_state["page_type"] = "done"
        return events

    # 2) Search results page
    if "total results:" in obs_low and "[sep] page " in obs_low:
        if k_state["current_asin"]:
            events["left_asin"] = _finalize_leaving_item(k_state)
        k_state["page_type"] = "results"

        page_asins: set[str] = set()
        for m_res in _RESULT_BLOCK_RE.finditer(obs):
            asin = _norm_ws(m_res.group(1))
            pb = _parse_price_bounds(m_res.group(3))
            if not asin or not _WS_ASIN_EXACT_RE.match(asin):
                continue
            page_asins.add(asin)
            if pb is not None:
                k_state["seen_items"][asin] = pb
                b_cls = _classify_budget(pb[0], pb[1], price_upper)
                if b_cls == "over":
                    k_state["hard_disqualified_asins"].add(asin)
                    k_state["viable_result_asins"].discard(asin)
                elif b_cls == "ok" and asin not in k_state["hard_disqualified_asins"]:
                    k_state["viable_result_asins"].add(asin)

        new_asins = page_asins - k_state["all_seen_result_asins"]
        events["new_result_asins"] = set(new_asins)
        k_state["all_seen_result_asins"].update(page_asins)

        if m_search:
            q_norm = _norm_ws(m_search.group(1))
            if q_norm in k_state["seen_queries"] or len(new_asins) == 0:
                events["is_duplicate_or_zero_gain_search"] = True
            if q_norm:
                k_state["seen_queries"].add(q_norm)
        return events

    # 3) Item page
    if "[sep] buy now" in obs_low:
        prev_page = k_state["page_type"]
        parsed_item = _parse_item_page_obs(obs, prompt_text=prompt_text)
        pb = parsed_item["price_bounds"]
        opt_to_grp = parsed_item["opt_to_group"]
        opt_vals = parsed_item["all_opt_values"]

        if click_arg and _WS_ASIN_EXACT_RE.match(click_arg):
            if k_state["current_asin"] and k_state["current_asin"] != click_arg:
                events["left_asin"] = _finalize_leaving_item(k_state)
            was_inspected = click_arg in k_state["inspected_item_asins"]
            if click_arg in k_state["left_inspected_asins"] and click_arg in k_state["hard_disqualified_asins"]:
                events["is_disqualified_item_revisit"] = True
            k_state["current_asin"] = click_arg
            if prev_page != "item" or events["left_asin"]:
                k_state["selected_options"] = {}
            k_state["inspected_item_asins"].add(click_arg)
            events["entered_asin"] = click_arg
            events["is_first_item_inspect"] = not was_inspected

        cur_asin = k_state["current_asin"]
        k_state["page_type"] = "item"
        k_state["page_opt_to_group"] = opt_to_grp
        k_state["page_opt_values"] = opt_vals
        if pb is not None:
            k_state["current_price_bounds"] = pb
            if cur_asin:
                k_state["seen_items"][cur_asin] = pb

        if cur_asin:
            eff_pb = pb or k_state["seen_items"].get(cur_asin)
            b_cls = _classify_budget(eff_pb[0], eff_pb[1], price_upper) if eff_pb is not None else "ambiguous"
            opts_ok = req_opt_vals.issubset(opt_vals)
            if b_cls == "over" or (len(req_opt_vals) > 0 and not opts_ok):
                k_state["hard_disqualified_asins"].add(cur_asin)
                k_state["viable_inspected_asins"].discard(cur_asin)
                k_state["viable_result_asins"].discard(cur_asin)
            elif b_cls == "ok" and opts_ok:
                k_state["viable_inspected_asins"].add(cur_asin)
                k_state["viable_result_asins"].add(cur_asin)

        # Option click on item page
        if (
            prev_page == "item"
            and click_arg
            and click_arg not in _NAV_CLICKABLES
            and not _WS_ASIN_EXACT_RE.match(click_arg)
            and click_arg in opt_vals
        ):
            grp = opt_to_grp.get(click_arg, f"opt_{click_arg}")
            prev_sel = k_state["selected_options"].get(grp)
            if prev_sel != click_arg:
                k_state["selected_options"][grp] = click_arg
                events["newly_selected_opt"] = click_arg
                events["option_state_changed"] = True

        return events

    # 4) Item subpage (`Description` / `Features` / `Reviews`)
    if "back to search" in obs_low and "< prev" in obs_low:
        k_state["page_type"] = "subpage"
        cur_asin = k_state["current_asin"]
        if cur_asin and click_arg in ("description", "features", "reviews", "attributes"):
            key = (cur_asin, click_arg)
            if key not in k_state["inspected_subpages"]:
                k_state["inspected_subpages"].add(key)
                events["is_first_subpage_inspect"] = True
        return events

    # 5) Search home / index page (`back to search`)
    if "instruction:" in obs_low and "[sep] search" in obs_low and "back to search" not in obs_low:
        if k_state["current_asin"]:
            events["left_asin"] = _finalize_leaving_item(k_state)
        k_state["page_type"] = "search"
        return events

    return events


def synthesize_webshop_v3_1_memory(
    k_state: dict[str, Any],
    goal_spec: dict[str, Any],
    max_entities: int = 3,
    max_checked: int = 8,
    entity_order: list[str] | None = None,
    checked_order: list[str] | None = None,
) -> str:
    """Deterministically synthesize a 100% schema-valid, zero-hallucination `webshop_v3_1` `<memory>`."""
    t_sum = str(goal_spec.get("target_summary", "product") or "product").replace(";", ",")
    cur_asin = str(k_state.get("current_asin", "") or "")
    item_str = cur_asin if cur_asin else "none"

    sel_map: dict[str, str] = k_state.get("selected_options", {}) if cur_asin else {}
    if sel_map:
        sel_str = ", ".join(f"{k}={v}" for k, v in sorted(sel_map.items()))
    else:
        sel_str = "none"

    # Viable candidates (excluding current_asin and disqualified items)
    cand_pool = list(entity_order) if entity_order is not None else sorted(k_state["viable_result_asins"])
    ent_items: list[str] = []
    seen_e: set[str] = set()
    for asin in cand_pool:
        if (
            not asin
            or asin == cur_asin
            or asin in seen_e
            or asin in k_state["hard_disqualified_asins"]
            or asin not in k_state["viable_result_asins"]
        ):
            continue
        pb = k_state["seen_items"].get(asin)
        if pb is None:
            continue
        seen_e.add(asin)
        ent_items.append(f"{asin} [price={_format_price_tag(pb[0], pb[1])}]")
        if len(ent_items) >= max_entities:
            break
    ent_str = "; ".join(ent_items) if ent_items else "none"

    # Ruled-out left items (excluding current_asin and any item in ent_items)
    chk_pool = (
        list(checked_order)
        if checked_order is not None
        else sorted(k_state["left_inspected_asins"] & k_state["hard_disqualified_asins"])
    )
    chk_items: list[str] = []
    seen_c: set[str] = set()
    for asin in chk_pool:
        if (
            not asin
            or asin == cur_asin
            or asin in seen_e
            or asin in seen_c
            or asin not in k_state["left_inspected_asins"]
        ):
            continue
        seen_c.add(asin)
        chk_items.append(asin)
    if len(chk_items) > max_checked:
        chk_items = chk_items[-max_checked:]
    chk_str = ", ".join(chk_items) if chk_items else "none"

    mem = f"Status: target={t_sum}; item={item_str}; selected={sel_str}\nEntities: {ent_str}\nChecked: {chk_str}"
    ok, err = validate_webshop_v3_1_memory(mem, is_initial_step=False)
    assert ok, f"Synthesized invalid webshop_v3_1 memory ({err}):\n{mem}"
    return mem


def _parse_selected_value_spans(raw_sel: str, base_offset: int) -> list[dict[str, Any]]:
    """Split `selected=...` body into option value spans (supports `k=v, k2=v2` including commas inside `v`)."""
    norm_all = _norm_ws(raw_sel)
    if norm_all in _EMPTY_TOKENS:
        return []

    # Split on commas followed by `<key>=` or `<key>:`, or plain commas if no `=`/`:` key-value pairs exist.
    has_kv = bool(re.search(r"[a-z0-9_ ]+\s*[=:]", raw_sel, flags=re.IGNORECASE))
    if has_kv:
        sep_iter = list(re.finditer(r",\s*(?=[a-z0-9_ ]+\s*[=:])", raw_sel, flags=re.IGNORECASE))
    else:
        sep_iter = list(re.finditer(r",", raw_sel))

    bounds: list[tuple[int, int]] = []
    cur = 0
    for m in sep_iter:
        bounds.append((cur, m.start()))
        cur = m.end()
    bounds.append((cur, len(raw_sel)))

    out: list[dict[str, Any]] = []
    for s_rel, e_rel in bounds:
        while s_rel < e_rel and raw_sel[s_rel].isspace():
            s_rel += 1
        while e_rel > s_rel and raw_sel[e_rel - 1].isspace():
            e_rel -= 1
        if s_rel >= e_rel:
            continue
        piece = raw_sel[s_rel:e_rel]
        val_txt = piece
        if "=" in piece:
            _, val_txt = piece.split("=", 1)
        elif ":" in piece:
            _, val_txt = piece.split(":", 1)
        out.append(
            {
                "val": _norm_ws(val_txt),
                "s": base_offset + s_rel,
                "e": base_offset + e_rel,
            }
        )
    return out


def _parse_webshop_v3_1_spans(mem_full_text: str) -> dict[str, Any] | None:
    parsed = _parse_structured_mem_spans(mem_full_text)
    if parsed is None:
        return None
    lines = parsed["lines"]
    if [ln["header"] for ln in lines] != ["status", "entities", "checked"]:
        return None

    st_line = lines[0]
    item_val = ""
    item_span: tuple[int, int] | None = None
    sel_raw = ""
    sel_span: tuple[int, int] | None = None
    sel_entries: list[dict[str, Any]] = []
    has_target = False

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
        if k_norm == "target":
            has_target = bool(val_txt.strip())
        elif k_norm == "item" and item_span is None:
            v_n = _norm_ws(val_txt)
            item_val = "" if v_n in _EMPTY_TOKENS else v_n
            item_span = (vs, it["e"])
        elif k_norm == "selected" and sel_span is None:
            sel_raw = val_txt.strip()
            sel_span = (vs, it["e"])
            sel_entries = _parse_selected_value_spans(mem_full_text[vs : it["e"]], vs)

    if not has_target or item_span is None or sel_span is None:
        return None

    ent_line = lines[1]
    ent_body_norm = _norm_ws(ent_line["body"])
    ent_is_none = ent_body_norm in _EMPTY_TOKENS
    ent_none_span = (ent_line["body_s"], ent_line["body_e"]) if ent_is_none else None
    ent_entries: list[dict[str, Any]] = []
    if not ent_is_none:
        for it in _split_delim_char_spans(ent_line["body"], ent_line["body_s"], ";"):
            txt = it["text"].strip()
            m_br = re.match(r"^([^\[\]]+?)\s*\[([^\[\]]*)\]\s*$", txt)
            malformed = False
            e_asin = ""
            p_bounds: tuple[float, float] | None = None
            if m_br is None:
                malformed = True
                e_asin = _norm_ws(txt)
            else:
                e_asin = _norm_ws(m_br.group(1))
                attr_txt = m_br.group(2)
                if not _WS_ASIN_EXACT_RE.match(e_asin) or "price=" not in attr_txt.lower():
                    malformed = True
                p_bounds = _parse_price_bounds(attr_txt)
                if p_bounds is None:
                    malformed = True
            ent_entries.append(
                {
                    "asin": e_asin,
                    "price_bounds": p_bounds,
                    "malformed": malformed,
                    "s": it["s"],
                    "e": it["e"],
                }
            )

    chk_line = lines[2]
    chk_body = chk_line["body"]
    chk_is_none = _norm_ws(chk_body) in _EMPTY_TOKENS
    chk_none_span = (chk_line["body_s"], chk_line["body_e"]) if chk_is_none else None
    chk_has_bad_delim = (not chk_is_none) and any(ch in chk_body for ch in (";", ":", "[", "]"))
    chk_entries: list[dict[str, Any]] = []
    if not chk_is_none and not chk_has_bad_delim:
        for it in _split_delim_char_spans(chk_body, chk_line["body_s"], ","):
            c_asin = _norm_ws(it["text"])
            bad_c = (not c_asin) or (c_asin in _EMPTY_TOKENS) or (not _WS_ASIN_EXACT_RE.match(c_asin))
            chk_entries.append(
                {
                    "asin": c_asin,
                    "malformed": bad_c,
                    "s": it["s"],
                    "e": it["e"],
                }
            )

    return {
        "lines": lines,
        "item_val": item_val,
        "item_span": item_span,
        "sel_is_none": _norm_ws(sel_raw) in _EMPTY_TOKENS,
        "sel_span": sel_span,
        "sel_entries": sel_entries,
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


def _extract_prev_ws_state(prev_mem_text: str) -> dict[str, Any]:
    raw = (prev_mem_text or "").strip()
    if not raw:
        return {"valid": True, "item": "", "sel_vals": set(), "ent_set": set(), "chk_list": [], "chk_set": set()}
    ok, _ = validate_webshop_v3_1_memory(raw, is_initial_step=False)
    sp = _parse_webshop_v3_1_spans(raw)
    if sp is None:
        return {"valid": False, "item": "", "sel_vals": set(), "ent_set": set(), "chk_list": [], "chk_set": set()}
    sel_vals = {e["val"] for e in sp["sel_entries"] if e["val"]}
    ent_set = {e["asin"] for e in sp["ent_entries"] if e["asin"] and not e["malformed"]}
    chk_list: list[str] = []
    chk_set: set[str] = set()
    for c in sp["chk_entries"]:
        ca = c["asin"]
        if ca and not c["malformed"] and ca not in chk_set:
            chk_set.add(ca)
            chk_list.append(ca)
    return {
        "valid": ok,
        "item": sp["item_val"],
        "sel_vals": sel_vals,
        "ent_set": ent_set,
        "chk_list": chk_list,
        "chk_set": chk_set,
    }


def _extract_decoded_action(resp_ids: list[int], tokenizer: Any) -> str:
    if not resp_ids:
        return ""
    text = tokenizer.decode(resp_ids, skip_special_tokens=True)
    m = _ACTION_TAG_RE.search(text or "")
    return _norm_ws(m.group(1)) if m else ""


def apply_webshop_fact_memory_credit(
    batch: DataProto,
    tokenizer: Any,
    fc_cfg: Any,
    diag_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Channel 1 (`<memory>` only): unified `A_fact` with `Checked` retention protection & `skip_pos` omit gate."""
    cfg = fc_cfg or {}
    lam = max(0.0, float(cfg.get("lambda_fact", 0.75)))
    cap_mag = max(0.5, float(cfg.get("max_abs_adv", 2.5)))
    checked_retention_enable = bool(cfg.get("checked_retention_enable", True))
    checked_retention_cap = max(1, int(cfg.get("checked_retention_cap", 8)))
    checked_omit_new_mode = str(cfg.get("checked_omit_new_mode", "skip_pos") or "skip_pos").lower()
    max_ent_pos_per_traj = int(cfg.get("max_ent_pos_per_traj", 3))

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
    prev_act_arr = nt.get("prev_action", None)
    exec_act_arr = nt.get("executed_action", None)
    prompt_arr = nt.get("prompt_text", None)
    traj_uid_arr = nt.get("traj_uid", None)
    turn_idx_arr = nt.get("turn_idx", None)

    traj_groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[idx]):
            continue
        t_uid = str(traj_uid_arr[idx]) if traj_uid_arr is not None else f"row_{idx}"
        t_pos = int(turn_idx_arr[idx]) if turn_idx_arr is not None else 0
        traj_groups[t_uid].append((t_pos, idx))

    n_rows_scanned = 0
    n_item_pos = n_item_neg = 0
    n_sel_pos = n_sel_neg = 0
    n_ent_pos = n_ent_neg = 0
    n_chk_pos = n_chk_neg = 0
    n_chk_retain_prot = n_chk_omit_gated = n_chk_del_none_neg = 0
    n_chk_append_opps = n_chk_co_retained = 0
    n_chk_new_opps = n_chk_new_written = n_chk_missed_new = 0
    n_chk_freeze_opps = n_chk_frozen = 0
    n_clip_rev_tokens = n_clip_rev_rows = 0
    row_delta_explicit = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_delta_prot = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_delta_uncapped = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    row_has_clip_rev = torch.zeros(len(batch), dtype=torch.float64) if diag_out is not None else None
    n_malformed_blocked = 0
    n_err_tokens = n_pos_tokens = n_zero_tokens = n_prot_tokens = 0
    grpo_mem_abs_sum = aux_mem_abs_sum = 0.0
    act_adv_max_diff = 0.0

    for _, t_rows in traj_groups.items():
        t_rows.sort(key=lambda x: x[0])
        if not t_rows:
            continue

        first_pos, first_idx = t_rows[0]
        first_prompt = str(prompt_arr[first_idx] or "") if prompt_arr is not None else ""
        first_obs = str(obs_arr[first_idx] or "") if obs_arr is not None else ""
        orig_goal = extract_webshop_goal_text(first_prompt, first_obs)
        gspec = parse_webshop_public_goal(orig_goal)
        price_upper = float(gspec["price_upper"])

        k_state = new_webshop_public_fact_store()
        rewarded_facts: set[tuple[str, str]] = set()
        prev_required_chk: set[str] = set()
        ent_pos_count = 0
        prev_row_action = ""

        for k, (t_pos, idx) in enumerate(t_rows):
            n_rows_scanned += 1
            obs = str(obs_arr[idx] or "") if obs_arr is not None else ""
            p_txt = str(prompt_arr[idx] or "") if prompt_arr is not None else ""
            prev_mem = str(prev_mem_arr[idx] or "") if prev_mem_arr is not None else ""

            in_act = ""
            if prev_act_arr is not None and str(prev_act_arr[idx] or "").strip():
                in_act = str(prev_act_arr[idx])
            elif k > 0:
                in_act = prev_row_action

            ev = update_webshop_public_facts(
                k_state,
                obs_text=obs,
                executed_action=in_act,
                goal_spec=gspec,
                prompt_text=p_txt,
                is_turn_zero=(k == 0 and t_pos == 0),
            )

            valid_len = int(resp_mask[idx].sum().item())
            valid_resp_ids = responses[idx, :valid_len].tolist() if valid_len > 0 else []
            if exec_act_arr is not None and str(exec_act_arr[idx] or "").strip():
                prev_row_action = str(exec_act_arr[idx])
            else:
                prev_row_action = _extract_decoded_action(valid_resp_ids, tokenizer)

            if valid_len <= 0:
                continue
            m_span = find_memory_token_span(valid_resp_ids, tokenizer)
            if m_span is None:
                continue
            s_idx, e_idx = m_span
            if e_idx <= s_idx:
                continue

            orig_row_adv = advantages[idx].detach().clone()
            mem_tok_ids = valid_resp_ids[s_idx:e_idx]
            mem_full, pref_lens = _prefix_char_offsets(mem_tok_ids, tokenizer)
            n_mem_tok = len(mem_tok_ids)
            mem_inner, inner_ok = extract_memory_block(mem_full, max_chars=MAX_MEMORY_CHARS)
            mem_valid, _ = (
                validate_webshop_v3_1_memory(mem_inner, is_initial_step=False)
                if inner_ok
                else (False, "extract_failed")
            )
            spans = _parse_webshop_v3_1_spans(mem_full)

            for tok_rel in range(e_idx - s_idx):
                tok_pos = s_idx + tok_rel
                if float(resp_mask[idx, tok_pos].item()) > 0.0:
                    grpo_mem_abs_sum += abs(float(orig_row_adv[tok_pos].item()))

            if spans is None:
                n_malformed_blocked += 1
                row_had_clip_rev = False
                for tok_rel in range(e_idx - s_idx):
                    tok_pos = s_idx + tok_rel
                    if float(resp_mask[idx, tok_pos].item()) <= 0.0:
                        continue
                    cur_a = float(advantages[idx, tok_pos].item())
                    uncapped = min(cur_a - lam, -lam)
                    new_a = max(-cap_mag, uncapped)
                    advantages[idx, tok_pos] = new_a
                    aux_mem_abs_sum += abs(new_a - cur_a)
                    n_err_tokens += 1
                    if new_a > cur_a + 1e-8:
                        n_clip_rev_tokens += 1
                        row_had_clip_rev = True
                    if row_delta_explicit is not None:
                        row_delta_explicit[idx] += new_a - cur_a
                        row_delta_uncapped[idx] += uncapped - cur_a
                if row_had_clip_rev:
                    n_clip_rev_rows += 1
                    if row_has_clip_rev is not None:
                        row_has_clip_rev[idx] = 1.0
                gt_item_fb = str(k_state["current_asin"] or "")
                prev_required_chk = (k_state["left_inspected_asins"] & k_state["hard_disqualified_asins"]) - (
                    {gt_item_fb} if gt_item_fb else set()
                )
                continue

            prev_st = _extract_prev_ws_state(prev_mem)
            neg_spans: list[tuple[int, int]] = []
            pos_spans: list[tuple[int, int]] = []
            zero_spans: list[tuple[int, int]] = []
            prot_spans: list[tuple[int, int]] = []

            if not mem_valid:
                n_malformed_blocked += 1

            # 1) Status: item=<asin|none>
            gt_item = str(k_state["current_asin"] or "")
            m_item = spans["item_val"]
            if m_item != gt_item:
                neg_spans.append(spans["item_span"])
                n_item_neg += 1
            elif gt_item:
                fkey = ("item", gt_item)
                if prev_st["item"] != gt_item and fkey not in rewarded_facts and mem_valid:
                    rewarded_facts.add(fkey)
                    pos_spans.append(spans["item_span"])
                    n_item_pos += 1
                elif prev_st["item"] == gt_item:
                    prot_spans.append(spans["item_span"])

            # 2) Status: selected=<...> (truthful active state, including wrong options)
            gt_sel_vals = set(k_state["selected_options"].values()) if gt_item else set()
            if not gt_sel_vals:
                if not spans["sel_is_none"]:
                    neg_spans.append(spans["sel_span"])
                    n_sel_neg += 1
            else:
                if spans["sel_is_none"]:
                    neg_spans.append(spans["sel_span"])
                    n_sel_neg += 1
                else:
                    written_sel: set[str] = set()
                    for se in spans["sel_entries"]:
                        sv = se["val"]
                        if not sv or sv not in gt_sel_vals or sv in written_sel:
                            neg_spans.append((se["s"], se["e"]))
                            n_sel_neg += 1
                        else:
                            written_sel.add(sv)
                    missing_sel = gt_sel_vals - written_sel
                    if ev["newly_selected_opt"] and ev["newly_selected_opt"] in missing_sel:
                        neg_spans.append(spans["sel_span"])
                        n_sel_neg += 1
                    else:
                        for se in spans["sel_entries"]:
                            sv = se["val"]
                            if sv in gt_sel_vals:
                                fkey = ("sel", f"{gt_item}:{sv}")
                                if (
                                    sv == ev["newly_selected_opt"]
                                    and not missing_sel
                                    and fkey not in rewarded_facts
                                    and mem_valid
                                ):
                                    rewarded_facts.add(fkey)
                                    pos_spans.append((se["s"], se["e"]))
                                    n_sel_pos += 1
                                elif sv in prev_st["sel_vals"]:
                                    prot_spans.append((se["s"], se["e"]))

            # 3) Entities: viable non-disqualified candidate items
            model_chk_set = {c["asin"] for c in spans["chk_entries"] if c["asin"] and not c["malformed"]}
            seen_ent_in_row: set[str] = set()
            if spans["ent_is_none"]:
                still_viable_prev = {
                    a
                    for a in prev_st["ent_set"]
                    if a != gt_item
                    and a not in k_state["hard_disqualified_asins"]
                    and a in k_state["viable_result_asins"]
                }
                if still_viable_prev and spans["ent_none_span"] is not None:
                    neg_spans.append(spans["ent_none_span"])
                    n_ent_neg += 1
            else:
                for ee in spans["ent_entries"]:
                    ea = ee["asin"]
                    espan = (ee["s"], ee["e"])
                    if (
                        ee["malformed"]
                        or not ea
                        or ea in seen_ent_in_row
                        or (gt_item and ea == gt_item)
                        or ea in model_chk_set
                        or ea not in k_state["seen_items"]
                        or ea in k_state["hard_disqualified_asins"]
                    ):
                        neg_spans.append(espan)
                        n_ent_neg += 1
                        continue
                    seen_ent_in_row.add(ea)
                    gt_pb = k_state["seen_items"][ea]
                    m_pb = ee["price_bounds"]
                    if m_pb is None or (
                        abs(m_pb[0] - gt_pb[0]) > 0.05 and abs(m_pb[1] - gt_pb[1]) > 0.05
                    ):
                        neg_spans.append(espan)
                        n_ent_neg += 1
                        continue
                    b_cls = _classify_budget(gt_pb[0], gt_pb[1], price_upper)
                    if b_cls != "ok":
                        # Straddling ambiguous price range -> neutral 0.0
                        zero_spans.append(espan)
                        continue
                    fkey = ("ent", ea)
                    if (
                        ea not in prev_st["ent_set"]
                        and fkey not in rewarded_facts
                        and ent_pos_count < max_ent_pos_per_traj
                        and mem_valid
                    ):
                        rewarded_facts.add(fkey)
                        ent_pos_count += 1
                        pos_spans.append(espan)
                        n_ent_pos += 1
                    elif ea in prev_st["ent_set"]:
                        prot_spans.append(espan)

            # 4) Checked: ruled-out left ASINs with F-R retention protection & skip_pos omit gate
            allowed_chk = set(k_state["left_inspected_asins"]) - ({gt_item} if gt_item else set())
            required_chk = (k_state["left_inspected_asins"] & k_state["hard_disqualified_asins"]) - (
                {gt_item} if gt_item else set()
            )
            prev_valid_chk_list = [
                a for a in prev_st["chk_list"] if a in allowed_chk and a not in seen_ent_in_row
            ]
            protected_prev_chk = set(prev_valid_chk_list[-checked_retention_cap:])

            newly_req_chk = (required_chk - prev_required_chk) - prev_st["chk_set"]
            valid_cur_chk: set[str] = set()
            if spans["chk_has_bad_delim"]:
                neg_spans.append(spans["chk_body_span"])
                n_chk_neg += 1
            elif spans["chk_is_none"]:
                if (protected_prev_chk & required_chk) and checked_retention_enable and spans["chk_none_span"]:
                    neg_spans.append(spans["chk_none_span"])
                    n_chk_del_none_neg += 1
            else:
                seen_chk_row: set[str] = set()
                for ce in spans["chk_entries"]:
                    ca = ce["asin"]
                    cspan = (ce["s"], ce["e"])
                    if (
                        ce["malformed"]
                        or not ca
                        or ca in seen_chk_row
                        or (gt_item and ca == gt_item)
                        or ca in seen_ent_in_row
                        or ca not in allowed_chk
                    ):
                        neg_spans.append(cspan)
                        n_chk_neg += 1
                        continue
                    seen_chk_row.add(ca)
                    valid_cur_chk.add(ca)

                omitted_prev_chk = protected_prev_chk - valid_cur_chk
                has_new_req_chk = any(
                    (ca in required_chk and ca not in prev_st["chk_set"]) for ca in valid_cur_chk
                )
                if protected_prev_chk and has_new_req_chk:
                    n_chk_append_opps += 1
                    if not omitted_prev_chk:
                        n_chk_co_retained += 1

                for ce in spans["chk_entries"]:
                    ca = ce["asin"]
                    cspan = (ce["s"], ce["e"])
                    if ca not in valid_cur_chk:
                        continue
                    if checked_retention_enable and ca in protected_prev_chk:
                        prot_spans.append(cspan)
                        n_chk_retain_prot += 1
                    elif ca in required_chk and ca not in prev_st["chk_set"]:
                        if checked_retention_enable and omitted_prev_chk and checked_omit_new_mode == "skip_pos":
                            n_chk_omit_gated += 1
                        else:
                            fkey = ("chk", ca)
                            if fkey not in rewarded_facts and mem_valid:
                                rewarded_facts.add(fkey)
                                pos_spans.append(cspan)
                                n_chk_pos += 1

            if newly_req_chk and len(prev_valid_chk_list) < checked_retention_cap:
                written_new = newly_req_chk & valid_cur_chk
                n_chk_new_opps += len(newly_req_chk)
                n_chk_new_written += len(written_new)
                n_chk_missed_new += len(newly_req_chk) - len(written_new)
                if protected_prev_chk:
                    n_chk_freeze_opps += 1
                    if (not written_new) and (valid_cur_chk == set(prev_valid_chk_list)):
                        n_chk_frozen += 1
            prev_required_chk = set(required_chk)

            neg_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, neg_spans)
            pos_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, pos_spans)
            zero_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, zero_spans)
            prot_mask = _char_spans_to_tok_mask(n_mem_tok, pref_lens, prot_spans)

            row_had_clip_rev = False
            for tok_rel in range(len(mem_tok_ids)):
                tok_pos = s_idx + tok_rel
                if float(resp_mask[idx, tok_pos].item()) <= 0.0:
                    continue
                cur_a = float(advantages[idx, tok_pos].item())
                if neg_mask[tok_rel]:
                    uncapped = min(cur_a - lam, -lam)
                    new_a = max(-cap_mag, uncapped)
                    advantages[idx, tok_pos] = new_a
                    aux_mem_abs_sum += abs(new_a - cur_a)
                    n_err_tokens += 1
                    if new_a > cur_a + 1e-8:
                        n_clip_rev_tokens += 1
                        row_had_clip_rev = True
                    if row_delta_explicit is not None:
                        row_delta_explicit[idx] += new_a - cur_a
                        row_delta_uncapped[idx] += uncapped - cur_a
                elif zero_mask[tok_rel]:
                    new_a = 0.0
                    advantages[idx, tok_pos] = new_a
                    aux_mem_abs_sum += abs(cur_a)
                    n_zero_tokens += 1
                    if row_delta_explicit is not None:
                        row_delta_explicit[idx] += new_a - cur_a
                        row_delta_uncapped[idx] += new_a - cur_a
                elif pos_mask[tok_rel]:
                    uncapped = max(cur_a, 0.0) + lam
                    new_a = min(cap_mag, uncapped)
                    advantages[idx, tok_pos] = new_a
                    aux_mem_abs_sum += abs(new_a - cur_a)
                    n_pos_tokens += 1
                    if new_a < cur_a - 1e-8:
                        n_clip_rev_tokens += 1
                        row_had_clip_rev = True
                    if row_delta_explicit is not None:
                        row_delta_explicit[idx] += new_a - cur_a
                        row_delta_uncapped[idx] += uncapped - cur_a
                elif prot_mask[tok_rel]:
                    new_a = max(cur_a, 0.0)
                    advantages[idx, tok_pos] = new_a
                    aux_mem_abs_sum += abs(new_a - cur_a)
                    n_prot_tokens += 1
                    if row_delta_prot is not None:
                        row_delta_prot[idx] += new_a - cur_a
                        row_delta_uncapped[idx] += new_a - cur_a
            if row_had_clip_rev:
                n_clip_rev_rows += 1
                if row_has_clip_rev is not None:
                    row_has_clip_rev[idx] = 1.0

            if s_idx > 0:
                act_adv_max_diff = max(
                    act_adv_max_diff,
                    float((advantages[idx, :s_idx] - orig_row_adv[:s_idx]).abs().max().item()),
                )
            if e_idx < l_resp:
                act_adv_max_diff = max(
                    act_adv_max_diff,
                    float((advantages[idx, e_idx:] - orig_row_adv[e_idx:]).abs().max().item()),
                )

    assert act_adv_max_diff == 0.0, f"WebShop A_fact leaked outside <memory>: {act_adv_max_diff}"
    if diag_out is not None:
        diag_out["row_delta_explicit"] = row_delta_explicit
        diag_out["row_delta_prot"] = row_delta_prot
        diag_out["row_delta_uncapped"] = row_delta_uncapped
        diag_out["row_has_clip_rev"] = row_has_clip_rev

    out: dict[str, float] = {
        "fact_credit/n_rows_scanned": float(n_rows_scanned),
        "fact_credit/n_hold_pos": float(n_item_pos),
        "fact_credit/n_hold_neg": float(n_item_neg),
        "fact_credit/n_state_pos": float(n_sel_pos),
        "fact_credit/n_state_neg": float(n_sel_neg),
        "fact_credit/n_ent_pos": float(n_ent_pos),
        "fact_credit/n_ent_neg": float(n_ent_neg),
        "fact_credit/n_chk_pos": float(n_chk_pos),
        "fact_credit/n_chk_neg": float(n_chk_neg),
        "fact_credit/n_chk_retain_protected": float(n_chk_retain_prot),
        "fact_credit/n_chk_del_none_neg": float(n_chk_del_none_neg),
        "fact_credit/n_chk_omit_gated": float(n_chk_omit_gated),
        "fact_credit/n_chk_append_opps": float(n_chk_append_opps),
        "fact_credit/n_chk_new_opps": float(n_chk_new_opps),
        "fact_credit/n_chk_new_written": float(n_chk_new_written),
        "fact_credit/n_chk_missed_new": float(n_chk_missed_new),
        "fact_credit/n_chk_freeze_opps": float(n_chk_freeze_opps),
        "fact_credit/n_chk_frozen": float(n_chk_frozen),
        "fact_credit/n_clip_rev_tokens": float(n_clip_rev_tokens),
        "fact_credit/n_clip_rev_rows": float(n_clip_rev_rows),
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
        out["fact_credit/chk_co_retain_rate"] = float(n_chk_co_retained / n_chk_append_opps)
    if n_chk_new_opps > 0:
        out["fact_credit/chk_append_recall"] = float(n_chk_new_written / n_chk_new_opps)
    if n_chk_freeze_opps > 0:
        out["fact_credit/chk_freeze_rate"] = float(n_chk_frozen / n_chk_freeze_opps)
    return out


def compute_webshop_goal_potential(
    k_state: dict[str, Any],
    goal_spec: dict[str, Any],
    step_won: bool = False,
) -> float:
    """Compute zero-Oracle conjunctive viable-item milestone potential `Phi_webshop(K_t, G) in [0, 1]`."""
    if step_won:
        return 1.0
    g_opts: dict[str, str] = goal_spec.get("goal_options") or {}
    m_req = len(g_opts)
    if m_req <= 0:
        return 0.0
    cur_asin = str(k_state.get("current_asin", "") or "")
    if not cur_asin or cur_asin not in k_state.get("viable_inspected_asins", set()):
        return 0.0
    active_vals = {_norm_ws(v) for v in k_state.get("selected_options", {}).values() if _norm_ws(v)}
    matched = sum(1 for req_v in g_opts.values() if _norm_ws(req_v) in active_vals)
    return float(min(m_req, matched)) / float(m_req + 1)


def apply_webshop_progress_credit(
    batch: DataProto,
    tokenizer: Any,
    prog_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Channel 2 (`<think>`+`<action>` only): `A_progress` + `F-RE` revisit masking & info-gain exploration."""
    cfg = prog_cfg or {}
    lam = max(0.0, float(cfg.get("lambda_prog", 0.5)))
    gamma = float(cfg.get("gamma", 0.85))
    reg_weight = max(0.0, float(cfg.get("regression_weight", 1.0)))
    clip_norm = max(0.5, float(cfg.get("max_norm_credit", 2.0)))
    max_abs_aux = max(0.5, float(cfg.get("max_abs_aux", cfg.get("max_abs_adv", 3.0))))
    mask_empty_revisit_pos_prog = bool(cfg.get("mask_empty_revisit_pos_prog", False))
    explore_enable = bool(cfg.get("explore_enable", False))
    explore_lambda = max(0.0, float(cfg.get("explore_lambda", 0.10)))
    explore_max_novel_steps = max(0, int(cfg.get("explore_max_novel_steps", 5)))
    elim_recovery_enable = bool(cfg.get("elim_recovery_enable", False))
    elim_recovery_max_events = max(0, int(cfg.get("elim_recovery_max_events", 2)))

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
    prompt_arr = nt.get("prompt_text", None)
    exec_act_arr = nt.get("executed_action", None)
    uid_arr = nt.get("uid", None)
    traj_uid_arr = nt.get("traj_uid", None)
    turn_idx_arr = nt.get("turn_idx", None)
    rewards_arr = nt.get("rewards", None)
    ep_rewards_arr = nt.get("episode_rewards", None)
    valid_act_arr = nt.get("is_action_valid", None)
    no_eff_arr = nt.get("is_no_effect", None)

    mem_before_list: list[tuple[int, int, torch.Tensor]] = []
    decision_spans: dict[int, tuple[int, int]] = {}
    traj_groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[idx]):
            continue
        t_uid = str(traj_uid_arr[idx]) if traj_uid_arr is not None else f"row_{idx}"
        t_pos = int(turn_idx_arr[idx]) if turn_idx_arr is not None else 0
        traj_groups[t_uid].append((t_pos, idx))

    raw_u_by_row: dict[int, float] = {}
    uid_rows: dict[str, list[int]] = defaultdict(list)
    aimless_revisit_rows: set[int] = set()
    full_spec_buy_rows: set[int] = set()
    explore_bonus_by_row: dict[int, float] = {}

    n_rows_scanned = 0
    n_unclosed_mem_skipped = 0
    n_milestone_advances = 0
    n_regressions = 0
    n_discounted_search_steps = 0
    n_explore_zero_prog_trajs = 0
    n_elim_recovery_rows = 0

    for _, t_rows in traj_groups.items():
        t_rows.sort(key=lambda x: x[0])
        m = len(t_rows)
        if m == 0:
            continue

        first_pos, first_idx = t_rows[0]
        first_prompt = str(prompt_arr[first_idx] or "") if prompt_arr is not None else ""
        first_obs = str(obs_arr[first_idx] or "") if obs_arr is not None else ""
        orig_goal = extract_webshop_goal_text(first_prompt, first_obs)
        gspec = parse_webshop_public_goal(orig_goal)

        k_state = new_webshop_public_fact_store()
        update_webshop_public_facts(
            k_state,
            obs_text=first_obs,
            executed_action="",
            goal_spec=gspec,
            prompt_text=first_prompt,
            is_turn_zero=(first_pos == 0),
        )
        phi_cur = compute_webshop_goal_potential(k_state, gspec, step_won=False)
        phi_hwm = phi_cur
        seg_start = 0
        u_traj = [0.0] * m
        traj_novel_rows: list[int] = []
        pending_disq_exit: tuple[str, int] | None = None
        credited_elim_asins: set[str] = set()
        traj_elim_rows: list[int] = []

        for k, (t_pos, r_idx) in enumerate(t_rows):
            n_rows_scanned += 1
            valid_len = int(resp_mask[r_idx].sum().item())
            valid_resp_ids: list[int] = []
            if valid_len > 0:
                valid_resp_ids = responses[r_idx, :valid_len].tolist()
                m_span = find_memory_token_span(valid_resp_ids, tokenizer)
                if m_span is not None:
                    _, e_idx = m_span
                    mem_before_list.append((r_idx, e_idx, advantages[r_idx, :e_idx].detach().clone()))
                    if e_idx < valid_len:
                        decision_spans[r_idx] = (e_idx, valid_len)
                else:
                    n_unclosed_mem_skipped += 1
                    mem_before_list.append((r_idx, valid_len, advantages[r_idx, :valid_len].detach().clone()))

            act_k = ""
            if exec_act_arr is not None and str(exec_act_arr[r_idx] or "").strip():
                act_k = _norm_ws(str(exec_act_arr[r_idx]))
            elif valid_resp_ids:
                act_k = _extract_decoded_action(valid_resp_ids, tokenizer)

            step_won = False
            if rewards_arr is not None and rewards_arr[r_idx] is not None:
                step_won = float(rewards_arr[r_idx]) > 0.5
            elif k == m - 1 and ep_rewards_arr is not None and ep_rewards_arr[r_idx] is not None:
                step_won = float(ep_rewards_arr[r_idx]) > 0.5

            viable_found_before = len(k_state["viable_inspected_asins"]) > 0
            cur_asin_before = str(k_state.get("current_asin", "") or "")
            g_opts_req = gspec.get("goal_options") or {}
            active_vals_before = {
                _norm_ws(v) for v in k_state.get("selected_options", {}).values() if _norm_ws(v)
            }
            is_full_spec_buy_k = (
                act_k == "click[buy now]"
                and bool(cur_asin_before)
                and (cur_asin_before in k_state.get("viable_inspected_asins", set()))
                and all(_norm_ws(rv) in active_vals_before for rv in g_opts_req.values())
            )
            ev_next: dict[str, Any] = {}
            if k + 1 < m:
                next_r_idx = t_rows[k + 1][1]
                next_obs = str(obs_arr[next_r_idx] or "") if obs_arr is not None else ""
                next_prompt = str(prompt_arr[next_r_idx] or "") if prompt_arr is not None else ""
                ev_next = update_webshop_public_facts(
                    k_state,
                    obs_text=next_obs,
                    executed_action=act_k,
                    goal_spec=gspec,
                    prompt_text=next_prompt,
                    is_turn_zero=False,
                )

            phi_next = compute_webshop_goal_potential(k_state, gspec, step_won=step_won)
            if is_full_spec_buy_k and phi_next >= phi_cur - 1e-8:
                full_spec_buy_rows.add(r_idx)

            if k + 1 < m:
                act_valid_k = True if valid_act_arr is None else bool(valid_act_arr[r_idx])
                act_no_eff_k = False if no_eff_arr is None else bool(no_eff_arr[r_idx])

                if phi_next <= phi_cur + 1e-8 and (
                    bool(ev_next.get("is_duplicate_or_zero_gain_search", False))
                    or bool(ev_next.get("is_disqualified_item_revisit", False))
                ):
                    aimless_revisit_rows.add(r_idx)

                has_info_gain = (
                    len(ev_next.get("new_result_asins", set())) > 0
                    or bool(ev_next.get("is_first_item_inspect", False))
                )
                if (not viable_found_before) and act_valid_k and (not act_no_eff_k) and has_info_gain:
                    traj_novel_rows.append(r_idx)

                left_asin = str(ev_next.get("left_asin", "") or "").lower()
                if (
                    act_valid_k
                    and (not act_no_eff_k)
                    and left_asin
                    and (left_asin in k_state["hard_disqualified_asins"])
                    and (left_asin not in credited_elim_asins)
                ):
                    pending_disq_exit = (left_asin, r_idx)

                entered_asin = str(ev_next.get("entered_asin", "") or "").lower()
                if (
                    pending_disq_exit is not None
                    and act_valid_k
                    and (not act_no_eff_k)
                    and bool(ev_next.get("is_first_item_inspect", False))
                    and entered_asin
                ):
                    disq_asin, exit_r_idx = pending_disq_exit
                    if (
                        entered_asin != disq_asin
                        and disq_asin not in credited_elim_asins
                        and len(traj_elim_rows) < elim_recovery_max_events
                    ):
                        credited_elim_asins.add(disq_asin)
                        traj_elim_rows.append(exit_r_idx)
                    pending_disq_exit = None

            if phi_next > phi_hwm + 1e-8:
                delta_pos = phi_next - phi_hwm
                n_milestone_advances += 1
                for s in range(seg_start, k + 1):
                    r_s = t_rows[s][1]
                    act_ok = True
                    if s < k:
                        if valid_act_arr is not None and not bool(valid_act_arr[r_s]):
                            act_ok = False
                        if no_eff_arr is not None and bool(no_eff_arr[r_s]):
                            act_ok = False
                    if act_ok:
                        u_traj[s] += delta_pos * (gamma ** (k - s))
                        if s < k:
                            n_discounted_search_steps += 1
                phi_hwm = phi_next
                seg_start = k + 1
            elif phi_next < phi_cur - 1e-8:
                delta_neg = phi_next - phi_cur
                n_regressions += 1
                u_traj[k] += reg_weight * delta_neg
                seg_start = k + 1

            phi_cur = phi_next

        if phi_hwm <= 1e-8:
            n_explore_zero_prog_trajs += 1
            if explore_enable and explore_lambda > 0.0 and explore_max_novel_steps > 0:
                for exp_r_idx in traj_novel_rows[:explore_max_novel_steps]:
                    explore_bonus_by_row[exp_r_idx] = explore_lambda

        if (
            elim_recovery_enable
            and explore_enable
            and explore_lambda > 0.0
            and elim_recovery_max_events > 0
            and traj_elim_rows
        ):
            for exit_r_idx in traj_elim_rows[:elim_recovery_max_events]:
                if exit_r_idx not in explore_bonus_by_row:
                    explore_bonus_by_row[exit_r_idx] = explore_lambda
                    n_elim_recovery_rows += 1

        for k, (_, r_idx) in enumerate(t_rows):
            raw_u_by_row[r_idx] = u_traj[k]
            g_uid = str(uid_arr[r_idx]) if uid_arr is not None else "global"
            uid_rows[g_uid].append(r_idx)

    n_pos_rows = n_neg_rows = n_decision_tokens = n_active_groups = 0
    n_revisit_pos_masked = n_full_spec_buy_neg_masked = n_explore_bonus_rows = 0
    grpo_dec_abs_sum = aux_dec_abs_sum = explore_dec_abs_sum = 0.0

    for r_idx, (d_start, d_end) in decision_spans.items():
        for tok_i in range(d_start, d_end):
            if float(resp_mask[r_idx, tok_i].item()) > 0.0:
                grpo_dec_abs_sum += abs(float(advantages[r_idx, tok_i].item()))

    for _, g_indices in uid_rows.items():
        if not g_indices:
            continue
        vals = np.array([raw_u_by_row[i] for i in g_indices], dtype=np.float64)
        std_g = float(np.std(vals, ddof=0))
        has_prog_group = (std_g > 1e-6) and (lam > 0.0)
        mu_g = max(0.0, float(np.mean(vals))) if has_prog_group else 0.0
        if has_prog_group:
            n_active_groups += 1
        elif not explore_enable or explore_lambda <= 0.0:
            continue

        for r_idx in g_indices:
            if r_idx not in decision_spans:
                continue
            d_start, d_end = decision_spans[r_idx]
            delta_prog = 0.0
            if has_prog_group:
                norm_u = float(np.clip((raw_u_by_row[r_idx] - mu_g) / (std_g + 1e-6), -clip_norm, clip_norm))
                delta_prog = max(-max_abs_aux, min(max_abs_aux, lam * norm_u))
                if mask_empty_revisit_pos_prog and (r_idx in aimless_revisit_rows) and delta_prog > 0.0:
                    delta_prog = 0.0
                    n_revisit_pos_masked += 1
                if (r_idx in full_spec_buy_rows) and delta_prog < 0.0:
                    delta_prog = 0.0
                    n_full_spec_buy_neg_masked += 1

            delta_exp = explore_bonus_by_row.get(r_idx, 0.0)
            if delta_exp > 0.0:
                n_explore_bonus_rows += 1

            delta_adv = max(-max_abs_aux, min(max_abs_aux, delta_prog + delta_exp))
            if abs(delta_adv) <= 1e-8:
                continue
            if delta_adv > 0.0:
                n_pos_rows += 1
            else:
                n_neg_rows += 1
            for tok_i in range(d_start, d_end):
                if float(resp_mask[r_idx, tok_i].item()) <= 0.0:
                    continue
                orig_val = float(advantages[r_idx, tok_i].item())
                advantages[r_idx, tok_i] = orig_val + delta_adv
                aux_dec_abs_sum += abs(delta_adv)
                if delta_exp > 0.0:
                    explore_dec_abs_sum += abs(delta_exp)
                n_decision_tokens += 1

    mem_max_diff = 0.0
    for r_idx, e_idx, before_t in mem_before_list:
        if e_idx > 0:
            diff = float((advantages[r_idx, :e_idx] - before_t).abs().max().item())
            if diff > mem_max_diff:
                mem_max_diff = diff

    assert mem_max_diff == 0.0, f"WebShop A_progress leaked into <memory>: {mem_max_diff}"
    return {
        "progress_credit/n_rows_scanned": float(n_rows_scanned),
        "progress_credit/n_unclosed_mem_skipped": float(n_unclosed_mem_skipped),
        "progress_credit/n_active_groups": float(n_active_groups),
        "progress_credit/n_milestone_advances": float(n_milestone_advances),
        "progress_credit/n_discounted_search_steps": float(n_discounted_search_steps),
        "progress_credit/n_regressions": float(n_regressions),
        "progress_credit/n_pos_rows": float(n_pos_rows),
        "progress_credit/n_neg_rows": float(n_neg_rows),
        "progress_credit/n_decision_tokens": float(n_decision_tokens),
        "progress_credit/grpo_dec_abs_sum": float(grpo_dec_abs_sum),
        "progress_credit/aux_dec_abs_sum": float(aux_dec_abs_sum),
        "progress_credit/aux_to_grpo_abs_ratio": float(aux_dec_abs_sum / max(1e-8, grpo_dec_abs_sum)),
        "progress_credit/mem_adv_max_diff": float(mem_max_diff),
        "progress_credit/n_aimless_revisit_rows": float(len(aimless_revisit_rows)),
        "progress_credit/n_revisit_pos_masked": float(n_revisit_pos_masked),
        "progress_credit/n_full_spec_buy_neg_masked": float(n_full_spec_buy_neg_masked),
        "progress_credit/n_explore_zero_prog_trajs": float(n_explore_zero_prog_trajs),
        "progress_credit/n_explore_bonus_rows": float(n_explore_bonus_rows),
        "progress_credit/n_elim_recovery_rows": float(n_elim_recovery_rows),
        "progress_credit/explore_dec_abs_sum": float(explore_dec_abs_sum),
    }
