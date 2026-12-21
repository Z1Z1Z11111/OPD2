"""100% domain-agnostic model-maintained working memory (`memory_mode: self_memory`)."""
from __future__ import annotations

from collections import deque
import re
from typing import Any, List, Tuple

from .base import BaseMemory
from .working_memory import MemoryConfig


_MEMORY_TAG_RE = re.compile(r"<memory>(.*?)</memory>", re.IGNORECASE | re.DOTALL)
_V3_ENTRY_RE = re.compile(r"^([a-z0-9_][a-z0-9_ ]*?)\s*\[([^\[\]]+)\]$", re.IGNORECASE)
_V3_HELD_RE = re.compile(r"\b(?:holding|held)\s*[:=]\s*([^;|\n]+)", re.IGNORECASE)
_V3_STATE_ADJ_PREFIX_RE = re.compile(
    r"^(?:clean|cleaned|hot|heated|warm|cool|cooled|cold)\s+",
    re.IGNORECASE,
)
_V3_ENTITY_ID_RE = re.compile(r"^[a-z0-9_][a-z0-9_ ]*?\s+\d+$", re.IGNORECASE)
_V3_XML_LEAK_RE = re.compile(r"</?(?:memory|think|action)>", re.IGNORECASE)
_V3_1_FUTURE_RE = re.compile(
    r"\b(?:next\s*:|will\s+(?:go|search|check|open|take|put|move|heat|cool|clean|find)|need\s+to\s+|should\s+(?:go|check|search|open|find))\b",
    re.IGNORECASE,
)
_V3_1_PLACE_ITEM_RE = re.compile(r"^[a-z0-9_]+(?: [a-z0-9_]+)*$", re.IGNORECASE)
_CHECKED_FORBIDDEN_WORDS = frozenset(
    {
        "went",
        "go",
        "going",
        "opened",
        "open",
        "opening",
        "closed",
        "close",
        "closing",
        "took",
        "take",
        "taken",
        "put",
        "putting",
        "moved",
        "move",
        "tried",
        "try",
        "checked",
        "check",
        "examined",
        "examine",
        "looked",
        "look",
        "visited",
        "visit",
        "found",
        "see",
        "saw",
        "nothing",
        "empty",
        "no",
        "not",
        "is",
        "was",
        "were",
        "in",
        "on",
        "at",
        "from",
        "to",
        "with",
    }
)
EMPTY_V3_MEMORY = "Status: none\nEntities: none\nRuledOut: none"
EMPTY_V3_1_MEMORY = "Status: target=unknown; holding=none\nEntities: none\nChecked: none"
EMPTY_WEBSHOP_V3_1_MEMORY = "Status: target=unknown; item=none; selected=none\nEntities: none\nChecked: none"
_WS_ASIN_RE = re.compile(r"^b[a-z0-9]{9}$", re.IGNORECASE)
_WS_ENT_ENTRY_RE = re.compile(r"^(b[a-z0-9]{9})\s*\[([^\[\]]+)\]$", re.IGNORECASE)
_V3_LOC_KEYS = frozenset({"loc", "location", "at", "in", "on", "pos", "position"})
_V3_EMPTY_TOKENS = frozenset({"none", "nothing", "empty", "n/a"})


def _extract_held_entities_from_status(status_body: str, strip_target: bool = False) -> set[str]:
    """Canonically extract held entity IDs from `Status:`, handling adjectives (`hot apple 1`) and brackets (`apple 1 [state=hot]`)."""
    src = status_body or ""
    if strip_target:
        src = re.sub(r"(?i)\btarget\s*=\s*[^;|\n]*", " ", src)
    held: set[str] = set()
    for m in _V3_HELD_RE.finditer(src):
        raw_val = re.sub(r"\[.*$", "", m.group(1)).strip()
        norm_val = " ".join(raw_val.lower().split())
        if not norm_val or norm_val in _V3_EMPTY_TOKENS:
            continue
        norm_val = _V3_STATE_ADJ_PREFIX_RE.sub("", norm_val).strip()
        if norm_val and norm_val not in _V3_EMPTY_TOKENS and _V3_ENTITY_ID_RE.match(norm_val):
            held.add(norm_val)
    return held


def validate_v3_memory(
    text: str,
    is_initial_step: bool = False,
    goal_text: str | None = None,
) -> tuple[bool, str]:
    """Validate Schema v3 (`Status / Entities / RuledOut`) structural & single-source invariants."""
    if not text or not text.strip():
        return False, "empty_memory"
    stripped = text.strip()
    if stripped.endswith("..."):
        return False, "truncated_memory"
    if _V3_XML_LEAK_RE.search(stripped):
        return False, "nested_xml_tag"

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"expected_3_lines_got_{len(lines)}"
    expected_prefixes = ("status:", "entities:", "ruledout:")
    bodies: list[str] = []
    for ln, pref in zip(lines, expected_prefixes):
        if not ln.lower().startswith(pref):
            return False, f"bad_line_prefix_expected_{pref[:-1]}"
        body = ln[len(pref) :].strip()
        if not body:
            return False, f"empty_line_body_{pref[:-1]}"
        bodies.append(body)

    status_body, ent_body, ro_body = bodies
    if is_initial_step:
        if (
            status_body.lower() != "none"
            or ent_body.lower() != "none"
            or ro_body.lower() != "none"
        ):
            return False, "step0_must_be_all_none"
        return True, ""

    # Extract any entity claimed held in Status:
    held_entities = _extract_held_entities_from_status(status_body, strip_target=False)

    # Validate Entities: line
    if ent_body.lower() != "none":
        raw_parts = [p.strip() for p in ent_body.split(";")]
        if any(not p for p in raw_parts):
            return False, "empty_semicolon_entry_in_entities"
        seen_entities: set[str] = set()
        for part in raw_parts:
            mm = _V3_ENTRY_RE.match(part)
            if mm is None:
                return False, f"entity_missing_attr_brackets:{part[:40]}"
            ent_name = " ".join(mm.group(1).strip().lower().split())
            if not ent_name or ent_name in _V3_EMPTY_TOKENS:
                return False, "invalid_entity_name"
            if ent_name in seen_entities:
                return False, f"duplicate_entity:{ent_name}"
            seen_entities.add(ent_name)
            if ent_name in held_entities:
                return False, f"dual_write_held_and_entities:{ent_name}"
            if goal_text and not _entity_matches_causal_goal(ent_name, goal_text):
                return False, f"non_target_clutter_in_entities:{ent_name}"

            attr_str = mm.group(2).strip()
            attr_parts = [a.strip() for a in attr_str.split(",")]
            if any(not a or "=" not in a for a in attr_parts):
                return False, f"malformed_attr_in:{ent_name}"
            seen_keys: set[str] = set()
            has_loc = False
            for ap in attr_parts:
                k, v = ap.split("=", 1)
                k_clean = k.strip().lower()
                v_clean = " ".join(v.strip().lower().split())
                if not k_clean or not v_clean:
                    return False, f"empty_attr_kv_in:{ent_name}"
                if k_clean in seen_keys:
                    return False, f"duplicate_attr_key:{ent_name}.{k_clean}"
                seen_keys.add(k_clean)
                if k_clean in _V3_LOC_KEYS:
                    if v_clean in _V3_EMPTY_TOKENS:
                        return False, f"empty_loc_in:{ent_name}"
                    has_loc = True
            if not has_loc:
                return False, f"missing_loc_attr_in:{ent_name}"

    return True, ""


def _entity_matches_causal_goal(ent_name: str, goal_text: str) -> bool:
    """Domain-agnostic check: entity base noun (without trailing ID) appears in the user's causal Goal text."""
    base = re.sub(r"\s+\d+$", "", ent_name.strip().lower()).strip()
    if not base:
        return False
    words = re.findall(r"[a-z0-9_]+", goal_text.lower())
    word_set = set(words) | {w1 + w2 for w1, w2 in zip(words, words[1:])} | {
        w1 + w2 + w3 for w1, w2, w3 in zip(words, words[1:], words[2:])
    }
    forms = {base, base + "s", base + "es"}
    if base.endswith("fe"):
        forms.add(base[:-2] + "ves")
    if base.endswith("f"):
        forms.add(base[:-1] + "ves")
    if base.endswith("y"):
        forms.add(base[:-1] + "ies")
    return bool(forms & word_set)


def validate_v3_1_memory(
    text: str,
    is_initial_step: bool = False,
    goal_text: str | None = None,
) -> tuple[bool, str]:
    """Validate Schema v3.1 (`Status [target+holding] / Entities / Checked [verb-free noun list]`)."""
    if not text or not text.strip():
        return False, "empty_memory"
    stripped = text.strip()
    if stripped.endswith("..."):
        return False, "truncated_memory"
    if _V3_XML_LEAK_RE.search(stripped):
        return False, "nested_xml_tag"
    if _V3_1_FUTURE_RE.search(stripped):
        return False, "future_action_leak"

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"expected_3_lines_got_{len(lines)}"
    expected_prefixes = ("status:", "entities:", "checked:")
    bodies: list[str] = []
    for ln, pref in zip(lines, expected_prefixes):
        if not ln.lower().startswith(pref):
            return False, f"bad_line_prefix_expected_{pref[:-1]}"
        body = ln[len(pref) :].strip()
        if not body:
            return False, f"empty_line_body_{pref[:-1]}"
        bodies.append(body)

    status_body, ent_body, chk_body = bodies
    st_clauses = [c.strip() for c in status_body.split(";") if c.strip()]
    has_target = False
    has_holding_field = False
    for cl in st_clauses:
        low_cl = cl.lower()
        if low_cl.startswith("target="):
            t_val = cl.split("=", 1)[1].strip()
            if not t_val or t_val.lower() in ("none", "n/a"):
                return False, "empty_target_in_status"
            has_target = True
        elif low_cl.startswith(("holding=", "held=")):
            h_val = cl.split("=", 1)[1].strip()
            if not h_val:
                return False, "empty_holding_in_status"
            has_holding_field = True
    if not has_target:
        return False, "missing_target_in_status"
    if not has_holding_field:
        return False, "missing_holding_in_status"

    # Strip `target=...` before extracting held entities (handles `holding=hot apple 1` and `holding=apple 1 [state=hot]`)
    held_entities = _extract_held_entities_from_status(status_body, strip_target=True)

    if is_initial_step:
        if held_entities:
            return False, "step0_holding_must_be_none"
        if ent_body.lower() != "none" or chk_body.lower() != "none":
            return False, "step0_entities_and_checked_must_be_none"
        return True, ""

    # Validate Entities: line (exact same item-centric [loc=...] + exclusive partition as v3)
    if ent_body.lower() != "none":
        raw_parts = [p.strip() for p in ent_body.split(";")]
        if any(not p for p in raw_parts):
            return False, "empty_semicolon_entry_in_entities"
        seen_entities: set[str] = set()
        for part in raw_parts:
            mm = _V3_ENTRY_RE.match(part)
            if mm is None:
                return False, f"entity_missing_attr_brackets:{part[:40]}"
            ent_name = " ".join(mm.group(1).strip().lower().split())
            if not ent_name or ent_name in _V3_EMPTY_TOKENS:
                return False, "invalid_entity_name"
            if ent_name in seen_entities:
                return False, f"duplicate_entity:{ent_name}"
            seen_entities.add(ent_name)
            if ent_name in held_entities:
                return False, f"dual_write_held_and_entities:{ent_name}"
            if goal_text and not _entity_matches_causal_goal(ent_name, goal_text):
                return False, f"non_target_clutter_in_entities:{ent_name}"

            attr_str = mm.group(2).strip()
            attr_parts = [a.strip() for a in attr_str.split(",")]
            if any(not a or "=" not in a for a in attr_parts):
                return False, f"malformed_attr_in:{ent_name}"
            seen_keys: set[str] = set()
            has_loc = False
            for ap in attr_parts:
                k, v = ap.split("=", 1)
                k_clean = k.strip().lower()
                v_clean = " ".join(v.strip().lower().split())
                if not k_clean or not v_clean:
                    return False, f"empty_attr_kv_in:{ent_name}"
                if k_clean in seen_keys:
                    return False, f"duplicate_attr_key:{ent_name}.{k_clean}"
                seen_keys.add(k_clean)
                if k_clean in _V3_LOC_KEYS:
                    if v_clean in _V3_EMPTY_TOKENS:
                        return False, f"empty_loc_in:{ent_name}"
                    has_loc = True
            if not has_loc:
                return False, f"missing_loc_attr_in:{ent_name}"

    # Validate Checked: line (pure comma-separated noun list, ZERO verbs or narratives!)
    if chk_body.lower() != "none":
        if ";" in chk_body or ":" in chk_body or "[" in chk_body or "]" in chk_body:
            return False, "checked_must_be_comma_separated_names_only"
        chk_items = [c.strip() for c in chk_body.split(",")]
        if any(not c for c in chk_items):
            return False, "empty_comma_entry_in_checked"
        seen_places: set[str] = set()
        for item in chk_items:
            norm_item = " ".join(item.lower().split())
            if norm_item in _V3_EMPTY_TOKENS:
                return False, "none_mixed_with_places_in_checked"
            if not _V3_1_PLACE_ITEM_RE.match(norm_item):
                return False, f"invalid_checked_item_syntax:{item[:30]}"
            toks = norm_item.split()
            if len(toks) > 4 or any(t in _CHECKED_FORBIDDEN_WORDS for t in toks):
                return False, f"verb_or_prose_in_checked:{item[:30]}"
            if norm_item in seen_places:
                return False, f"duplicate_checked_place:{norm_item}"
            seen_places.add(norm_item)

    return True, ""


def validate_webshop_v3_1_memory(
    text: str,
    is_initial_step: bool = False,
) -> tuple[bool, str]:
    """Validate WebShop 3-line Schema `webshop_v3_1` (`Status / Entities / Checked`)."""
    if not text or not text.strip():
        return False, "empty_memory"
    stripped = text.strip()
    if stripped.endswith("..."):
        return False, "truncated_memory"
    if _V3_XML_LEAK_RE.search(stripped):
        return False, "nested_xml_tag"
    if _V3_1_FUTURE_RE.search(stripped):
        return False, "future_plan_in_memory"

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) != 3:
        return False, f"expected_3_lines_got_{len(lines)}"
    expected_prefixes = ("status:", "entities:", "checked:")
    bodies: list[str] = []
    for ln, pref in zip(lines, expected_prefixes):
        if not ln.lower().startswith(pref):
            return False, f"bad_line_prefix_expected_{pref[:-1]}"
        body = ln[len(pref) :].strip()
        if not body:
            return False, f"empty_line_body_{pref[:-1]}"
        bodies.append(body)

    status_body, ent_body, chk_body = bodies
    st_kv: dict[str, str] = {}
    for seg in status_body.split(";"):
        seg_s = seg.strip()
        if not seg_s or "=" not in seg_s:
            return False, "malformed_status_segment"
        k, v = seg_s.split("=", 1)
        kn = " ".join(k.strip().lower().split())
        vn = " ".join(v.strip().split())
        if not kn or not vn:
            return False, "empty_status_kv"
        st_kv[kn] = vn

    if "target" not in st_kv or "item" not in st_kv or "selected" not in st_kv:
        return False, "missing_required_status_keys"

    item_val = st_kv["item"].lower()
    active_item = ""
    if item_val not in _V3_EMPTY_TOKENS:
        if not _WS_ASIN_RE.match(item_val):
            return False, "invalid_status_item_asin"
        active_item = item_val

    if active_item == "" and st_kv["selected"].lower() not in _V3_EMPTY_TOKENS:
        return False, "selected_nonempty_without_item"

    ent_asins: set[str] = set()
    if ent_body.lower() not in _V3_EMPTY_TOKENS:
        for raw_e in ent_body.split(";"):
            es = raw_e.strip()
            if not es:
                return False, "empty_entities_entry"
            m_e = _WS_ENT_ENTRY_RE.match(es)
            if m_e is None:
                return False, "malformed_entities_entry"
            e_asin = m_e.group(1).lower()
            e_attr = m_e.group(2).strip().lower()
            if "price=" not in e_attr:
                return False, "entities_missing_price_attr"
            if e_asin in ent_asins:
                return False, "duplicate_entity_asin"
            if active_item and e_asin == active_item:
                return False, "dual_write_active_item_in_entities"
            ent_asins.add(e_asin)

    chk_asins: set[str] = set()
    if chk_body.lower() not in _V3_EMPTY_TOKENS:
        if any(ch in chk_body for ch in (";", ":", "[", "]")):
            return False, "bad_delimiter_in_checked"
        for raw_c in chk_body.split(","):
            cs = " ".join(raw_c.strip().lower().split())
            if not cs or not _WS_ASIN_RE.match(cs):
                return False, "invalid_checked_asin"
            if cs in chk_asins:
                return False, "duplicate_checked_asin"
            if active_item and cs == active_item:
                return False, "dual_write_active_item_in_checked"
            if cs in ent_asins:
                return False, "dual_write_entities_and_checked"
            chk_asins.add(cs)

    if is_initial_step and (active_item or ent_asins or chk_asins):
        return False, "step0_must_have_empty_item_entities_checked"
    return True, ""


def validate_memory_text(
    text: str,
    schema: str = "v2",
    is_initial_step: bool = False,
) -> tuple[bool, str]:
    """Validate `<memory>` inner text according to `schema` ('v2', 'v3', 'v3_1', or 'webshop_v3_1')."""
    sc = str(schema or "v2").lower()
    if sc == "v3":
        return validate_v3_memory(text, is_initial_step=is_initial_step)
    if sc == "v3_1":
        return validate_v3_1_memory(text, is_initial_step=is_initial_step)
    if sc == "webshop_v3_1":
        return validate_webshop_v3_1_memory(text, is_initial_step=is_initial_step)
    if not text or not text.strip():
        return False, "empty_memory"
    return True, ""

_SELF_MEMORY_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, maintain your concise working memory (current state, key locations discovered, and exploration progress) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_TEMPLATE_WITH_MEM_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise working memory (current state, key locations discovered, and remaining frontier) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_TEMPLATE_WITH_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise working memory (current state, key locations discovered, and remaining frontier) within <memory> </memory> tags.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_V3_TEMPLATE_NO_HIS = """
You are an expert interactive decision agent.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, maintain your concise 3-line working memory (`Status`, `Entities`, `RuledOut`) within <memory> </memory> tags. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_V3_TEMPLATE_WITH_MEM_NO_HIS = """
You are an expert interactive decision agent. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `RuledOut`) within <memory> </memory> tags. Overwrite only attributes changed by new evidence and keep other still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_V3_TEMPLATE_WITH_HIS = """
You are an expert interactive decision agent. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `RuledOut`) within <memory> </memory> tags. Overwrite only attributes changed by new evidence and keep other still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""


_SELF_MEMORY_V3_1_TEMPLATE_NO_HIS = """
You are an expert interactive decision agent.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, maintain your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags (`Status` keeps static `target=...; holding=...`, `Entities` keeps observed target items `entity [loc=...]`, `Checked` lists inspected place names only). Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_V3_1_TEMPLATE_WITH_MEM_NO_HIS = """
You are an expert interactive decision agent. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags. Keep `target=...` unchanged, record ONLY target-relevant items in `Entities`, append newly inspected places as bare names in `Checked`, and keep still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""

_SELF_MEMORY_V3_1_TEMPLATE_WITH_HIS = """
You are an expert interactive decision agent. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{memory_section}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
First, update your concise 3-line working memory (`Status`, `Entities`, `Checked`) within <memory> </memory> tags. Keep `target=...` unchanged, record ONLY target-relevant items in `Entities`, append newly inspected places as bare names in `Checked`, and keep still-valid entries unchanged. Do not write future actions inside <memory>.
Then, reason step-by-step about the current situation within <think> </think> tags.
Finally, choose an admissible action for the current step and present it within <action> </action> tags.
"""


def extract_memory_block(raw_response: str, max_chars: int = 1000) -> tuple[str, bool]:
    """Extract stripped content inside <memory>...</memory>, returning (text, is_valid)."""
    if not raw_response:
        return "", False
    match = _MEMORY_TAG_RE.search(raw_response)
    if match is None:
        return "", False
    content = match.group(1).strip()
    if not content:
        return "", False
    if max_chars > 0 and len(content) > max_chars:
        if max_chars <= 3:
            content = content[:max_chars]
        else:
            content = content[: max_chars - 3].rstrip() + "..."
    return content, True


def render_self_memory_prompt(
    task_description: str,
    step_count: int,
    history_length: int,
    action_history: str,
    current_observation: str,
    admissible_actions: str,
    previous_memory: str = "",
    schema: str = "v2",
) -> str:
    """Render the ALFWorld prompt for model-maintained `<memory>` episodes (`schema='v2'`, `'v3'`, or `'v3_1'`)."""
    sc = str(schema or "v2").lower()
    if sc == "v3_1":
        tpl_no_his = _SELF_MEMORY_V3_1_TEMPLATE_NO_HIS
        tpl_mem_no_his = _SELF_MEMORY_V3_1_TEMPLATE_WITH_MEM_NO_HIS
        tpl_with_his = _SELF_MEMORY_V3_1_TEMPLATE_WITH_HIS
    elif sc == "v3":
        tpl_no_his = _SELF_MEMORY_V3_TEMPLATE_NO_HIS
        tpl_mem_no_his = _SELF_MEMORY_V3_TEMPLATE_WITH_MEM_NO_HIS
        tpl_with_his = _SELF_MEMORY_V3_TEMPLATE_WITH_HIS
    else:
        tpl_no_his = _SELF_MEMORY_TEMPLATE_NO_HIS
        tpl_mem_no_his = _SELF_MEMORY_TEMPLATE_WITH_MEM_NO_HIS
        tpl_with_his = _SELF_MEMORY_TEMPLATE_WITH_HIS

    if step_count == 0:
        return tpl_no_his.format(
            current_observation=current_observation,
            admissible_actions=admissible_actions,
        )

    mem_clean = (previous_memory or "").strip()
    memory_section = f"Your previous working memory:\n{mem_clean}\n" if mem_clean else ""

    if history_length <= 0:
        return tpl_mem_no_his.format(
            task_description=task_description,
            step_count=step_count,
            memory_section=memory_section,
            current_step=step_count + 1,
            current_observation=current_observation,
            admissible_actions=admissible_actions,
        )

    return tpl_with_his.format(
        task_description=task_description,
        step_count=step_count,
        history_length=history_length,
        action_history=action_history,
        memory_section=memory_section,
        current_step=step_count + 1,
        current_observation=current_observation,
        admissible_actions=admissible_actions,
    )


class SelfMemoryEpisode:
    """Pure string carrier for model-maintained <memory> state across turns."""

    def __init__(
        self,
        history_length: int = 2,
        max_memory_chars: int = 1000,
        schema: str = "v2",
    ):
        self.history_length = history_length
        self.max_memory_chars = max_memory_chars
        self.schema = str(schema or "v2").lower()
        self.recent: deque[dict[str, str]] = deque(maxlen=max(0, history_length))
        self.previous_observation = ""
        self.step_count = 0
        self.task = ""
        self.current_memory = ""
        self.last_memory_valid = True
        self.last_memory_error = ""

    def reset(self, initial_observation: str, task: str | None = None) -> None:
        self.recent = deque(maxlen=max(0, self.history_length))
        self.previous_observation = initial_observation
        self.step_count = 0
        self.task = (task or "").strip()
        self.current_memory = ""
        self.last_memory_valid = True
        self.last_memory_error = ""

    def update(
        self,
        action: str,
        next_observation: str,
        raw_response: str = "",
        memory_text: str | None = None,
    ) -> None:
        self.step_count += 1
        if self.history_length > 0:
            if self.recent.maxlen != self.history_length:
                self.recent = deque(self.recent, maxlen=self.history_length)
            self.recent.append({"observation": self.previous_observation, "action": action})
        else:
            self.recent.clear()
        self.previous_observation = next_observation

        candidate = ""
        has_candidate = False
        if memory_text is not None:
            if memory_text.strip():
                candidate = memory_text.strip()
                if self.max_memory_chars > 0 and len(candidate) > self.max_memory_chars:
                    candidate = candidate[: self.max_memory_chars - 3].rstrip() + "..."
                has_candidate = True
        else:
            extracted, ok = extract_memory_block(raw_response, max_chars=self.max_memory_chars)
            if ok and extracted:
                candidate = extracted
                has_candidate = True

        if not has_candidate:
            self.last_memory_valid = False
            self.last_memory_error = "missing_memory_tags"
            if self.schema == "v3" and not self.current_memory:
                self.current_memory = EMPTY_V3_MEMORY
            elif self.schema == "v3_1" and not self.current_memory:
                self.current_memory = EMPTY_V3_1_MEMORY
            elif self.schema == "webshop_v3_1" and not self.current_memory:
                self.current_memory = EMPTY_WEBSHOP_V3_1_MEMORY
            return

        mem_ok, mem_err = validate_memory_text(candidate, schema=self.schema, is_initial_step=False)
        self.last_memory_valid = mem_ok
        self.last_memory_error = mem_err
        if mem_ok:
            self.current_memory = candidate
        elif self.schema == "v3" and not self.current_memory:
            # Never overwrite a valid previous v3 memory with invalid text; seed clean empty v3 if step 1 failed.
            self.current_memory = EMPTY_V3_MEMORY
        elif self.schema == "v3_1" and not self.current_memory:
            self.current_memory = EMPTY_V3_1_MEMORY
        elif self.schema == "webshop_v3_1" and not self.current_memory:
            self.current_memory = EMPTY_WEBSHOP_V3_1_MEMORY

    def get_recent_context(self) -> dict[str, Any]:
        window = list(self.recent)[-self.history_length :] if self.history_length > 0 else []
        start = self.step_count - len(window) + 1
        lines = [
            f"[Observation {number}: '{record['observation']}', Action {number}: '{record['action']}']"
            for number, record in enumerate(window, start=start)
        ]
        return {
            "action_history": "\n".join(lines),
            "history_length": len(window),
            "step_count": self.step_count,
        }

    def render(self) -> str:
        return self.current_memory if self.step_count > 0 else ""


class SelfMemoryContext:
    """Context provider compatible with agent.py and sft/prepare_data.py."""

    def __init__(self, history_length: int = 2, memory_config: MemoryConfig | None = None):
        self.history_length = history_length
        self.memory_config = memory_config or MemoryConfig(mode="self_memory")
        self.episode = SelfMemoryEpisode(
            history_length=history_length,
            schema=self.memory_config.schema,
        )

    def reset(self, state: dict) -> None:
        self.episode.reset(state["observation"], task=state.get("task"))

    def update(self, transition: dict, state: dict) -> None:
        self.episode.update(
            transition["action"],
            state["observation"],
            raw_response=transition.get("raw_response", ""),
            memory_text=transition.get("memory"),
        )

    def get_context(self) -> dict[str, Any]:
        ctx = self.episode.get_recent_context()
        ctx["working_memory"] = self.episode.render()
        return ctx


class SelfMemoryBatch(BaseMemory):
    """Batched pure-carrier memory manager compatible with AlfWorldEnvironmentManager."""

    def __init__(self, history_length: int = 2, max_memory_chars: int = 1000, schema: str = "v2"):
        self.history_length = history_length
        self.max_memory_chars = max_memory_chars
        self.schema = str(schema or "v2").lower()
        self._episodes: list[SelfMemoryEpisode] = []
        self._data: list[list[dict[str, Any]]] | None = None
        self.keys: list[str] | None = None
        self.batch_size = 0

    def __len__(self) -> int:
        return len(self._data) if self._data is not None else 0

    def __getitem__(self, idx: int) -> list[dict[str, Any]]:
        assert self._data is not None
        return self._data[idx]

    def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self._data = [[] for _ in range(batch_size)]
        self.keys = None
        self._episodes = [
            SelfMemoryEpisode(
                history_length=self.history_length,
                max_memory_chars=self.max_memory_chars,
                schema=self.schema,
            )
            for _ in range(batch_size)
        ]

    def observe_initial(self, text_obs: List[str], tasks: List[str] | None = None) -> None:
        for env_idx, obs in enumerate(text_obs):
            task = tasks[env_idx] if tasks is not None and env_idx < len(tasks) else None
            self._episodes[env_idx].reset(obs, task=task)

    def store(self, record: dict[str, List[Any]]) -> None:
        assert self._data is not None
        if self.keys is None:
            self.keys = [k for k in record.keys() if k not in ("next_obs", "raw_response", "memory_text")]
        actions = record["action"]
        next_obs = record.get("next_obs")
        raw_responses = record.get("raw_response")
        memory_texts = record.get("memory_text")
        for env_idx in range(self.batch_size):
            self._data[env_idx].append(
                {k: v[env_idx] for k, v in record.items() if k not in ("next_obs", "raw_response", "memory_text")}
            )
            nxt = next_obs[env_idx] if next_obs is not None else ""
            raw = raw_responses[env_idx] if raw_responses is not None else ""
            mem = memory_texts[env_idx] if memory_texts is not None else None
            self._episodes[env_idx].update(actions[env_idx], nxt, raw_response=raw, memory_text=mem)

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
    ) -> Tuple[List[str], List[int], List[str]]:
        assert self._data is not None
        memory_contexts, valid_lengths, previous_memories = [], [], []
        for env_idx in range(self.batch_size):
            ep = self._episodes[env_idx]
            ep.history_length = history_length
            if history_length <= 0:
                recent = []
            else:
                recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len
            lines = [
                f"[Observation {start_idx + j + 1}: '{rec[obs_key]}', Action {start_idx + j + 1}: '{rec[action_key]}']"
                for j, rec in enumerate(recent)
            ]
            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)
            previous_memories.append(ep.render())
        return memory_contexts, valid_lengths, previous_memories
