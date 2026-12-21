# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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
"""Inhibitory Coarse-to-Fine Working Memory for ALFWorld ReAct policies."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re
from typing import Any, Dict, List, Tuple

from .base import BaseMemory


VALID_MEMORY_MODES = ("recent", "working", "self_memory")
VALID_MEMORY_SCHEMAS = ("v2", "v3", "v3_1", "webshop_v3_1")

_ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

_ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

_WORKING_TEMPLATE_WITH_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
{working_memory}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

_WORKING_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
{working_memory}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

_ENTITY_RE = re.compile(r"\b([a-z0-9_]+ \d+)\b")
_RECEP_ACTION_RE = re.compile(r"^(?:go to|open|close)\s+([a-z0-9_ ]+? \d+)$")
_ARRIVE_RE = re.compile(r"^You arrive at ([a-z0-9_]+ \d+)\.(?:\s+(.*))?$")
_OPEN_RE = re.compile(r"^You open the ([a-z0-9_]+ \d+)\.\s+The \1 is open\.\s+In it, you see (.+)\.$")
_CLOSE_RE = re.compile(r"^You close the ([a-z0-9_]+ \d+)\.$")
_TAKE_RE = re.compile(r"^You pick up the ([a-z0-9_]+ \d+) from the ([a-z0-9_]+ \d+)\.$")
_MOVE_RE = re.compile(
    r"^You (?:move|put) the ([a-z0-9_]+ \d+) (?:to|in/on|in|on) the ([a-z0-9_]+ \d+)\.$"
)
_TRANSFORM_RE = re.compile(
    r"^You (clean|heat|cool) the ([a-z0-9_]+ \d+) using the ([a-z0-9_]+ \d+)\.$"
)
_TURN_ON_RE = re.compile(r"^You turn on the ([a-z0-9_]+ \d+)\.$")
_ON_SEE_RE = re.compile(r"^On the ([a-z0-9_]+ \d+), you see (.+)\.$")
_OPEN_SEE_RE = re.compile(r"^The ([a-z0-9_]+ \d+) is open\.\s+In it, you see (.+)\.$")
_CLOSED_ONLY_RE = re.compile(r"^The ([a-z0-9_]+ \d+) is closed\.$")
_FACING_RE = re.compile(r"^You are facing the ([a-z0-9_]+ \d+)(?:,\s+and ([a-z0-9_]+ \d+))?\.\s+Next to it, you see (.+)\.$")
_NORMAL_EXAM_RE = re.compile(r"^This is a normal ([a-z0-9_]+ \d+)\.\s+In it, you see (.+)\.$")
_STATE_EXAM_RE = re.compile(r"^This is a (clean|cold|hot) ([a-z0-9_]+ \d+)\.$")
_CARRY_RE = re.compile(r"^You are carrying: a ([a-z0-9_]+ \d+)\.$")
_ROOM_AROUND_RE = re.compile(r"Looking quickly around you, you see ([^.\n]+)\.")

_TASK_TWO_RE = re.compile(r"^(?:put|find)\s+two\s+(\S+)\s+(?:and\s+put\s+them\s+)?(?:in|on)\s+(\S+)$")
_TASK_TRANSFORM_RE = re.compile(r"^(clean|cool|heat)\s+some\s+(\S+)\s+and\s+put\s+it\s+(?:in|on)\s+(\S+)$")
_TASK_PUT_RE = re.compile(r"^put\s+(?:a|an|some)\s+(?:(clean|cool|hot)\s+)?(\S+)\s+(?:in|on)\s+(\S+)$")
_TASK_EXAMINE_RE = re.compile(r"^examine\s+the\s+(\S+)\s+with\s+the\s+(\S+)$")
_TASK_LOOK_AT_RE = re.compile(r"^look\s+at\s+(\S+)\s+under\s+the\s+(\S+)$")

_TRANSFORM_APPLIANCE = {
    "clean": "sinkbasin",
    "cool": "fridge",
    "heat": "microwave",
}
_STATE_ADJ_MAP = {
    "clean": "clean",
    "cold": "cool",
    "cool": "cool",
    "hot": "heat",
}
_STATE_LABEL = {
    "clean": "clean",
    "cool": "cooled",
    "heat": "heated",
}


@dataclass(frozen=True)
class MemoryConfig:
    """Configuration for history/working memory construction and ablation switches."""

    mode: str = "recent"
    schema: str = "v2"
    enable_frontier: bool = True
    enable_state_tracking: bool = True
    enable_failure_inhibition: bool = True
    enable_stage_routing: bool = True
    enable_c2f_recall: bool = True
    max_frontier_items: int = 16
    max_c2f_snippets: int = 2


@dataclass(frozen=True)
class TaskSpec:
    """Structured goal specification parsed from an ALFWorld task description."""

    task_type: str
    target_obj: str | None
    target_recep: str | None
    required_transform: str | None
    appliance: str | None
    target_count: int


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _validate_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def parse_memory_config(config: dict | None) -> MemoryConfig:
    """Parse and validate memory configuration from flat or nested config dicts."""
    if not config:
        return MemoryConfig()

    mem_section = config.get("memory")
    if mem_section is None:
        mem_section = {}
    elif not isinstance(mem_section, dict):
        raise ValueError(f"memory config section must be a dict, got {type(mem_section).__name__}")

    if "mode" in mem_section and mem_section["mode"] is not None:
        raw_mode = mem_section["mode"]
    else:
        raw_mode = config.get("memory_mode", "recent")
    mode = str(raw_mode).lower() if isinstance(raw_mode, str) else raw_mode
    if mode not in VALID_MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {VALID_MEMORY_MODES}, got {raw_mode!r}")

    if "schema" in mem_section and mem_section["schema"] is not None:
        raw_schema = mem_section["schema"]
    else:
        raw_schema = config.get("memory_schema", "v2")
    schema = str(raw_schema).lower() if isinstance(raw_schema, str) else raw_schema
    if schema not in VALID_MEMORY_SCHEMAS:
        raise ValueError(f"memory_schema must be one of {VALID_MEMORY_SCHEMAS}, got {raw_schema!r}")

    def _get_flag(key: str, default: bool) -> bool:
        if key in mem_section and mem_section[key] is not None:
            val = mem_section[key]
        elif f"memory_{key}" in config and config[f"memory_{key}"] is not None:
            val = config[f"memory_{key}"]
        else:
            val = default
        return _validate_bool(val, key)

    def _get_int(key: str, default: int, minimum: int) -> int:
        if key in mem_section and mem_section[key] is not None:
            val = mem_section[key]
        elif f"memory_{key}" in config and config[f"memory_{key}"] is not None:
            val = config[f"memory_{key}"]
        else:
            val = default
        return _validate_int(val, key, minimum)

    return MemoryConfig(
        mode=mode,
        schema=schema,
        enable_frontier=_get_flag("enable_frontier", True),
        enable_state_tracking=_get_flag("enable_state_tracking", True),
        enable_failure_inhibition=_get_flag("enable_failure_inhibition", True),
        enable_stage_routing=_get_flag("enable_stage_routing", True),
        enable_c2f_recall=_get_flag("enable_c2f_recall", True),
        max_frontier_items=_get_int("max_frontier_items", 16, 1),
        max_c2f_snippets=_get_int("max_c2f_snippets", 2, 0),
    )


_ABLATION_FLAGS = (
    ("--no-frontier", "no_frontier", "enable_frontier", "Disable unexplored frontier view"),
    ("--no-state-tracking", "no_state_tracking", "enable_state_tracking", "Disable state/placement tracking"),
    ("--no-failure-inhibition", "no_failure_inhibition", "enable_failure_inhibition", "Disable failure/nonexistent-ID inhibition"),
    ("--no-stage-routing", "no_stage_routing", "enable_stage_routing", "Disable subgoal stage routing/eviction"),
    ("--no-c2f-recall", "no_c2f_recall", "enable_c2f_recall", "Disable C2F lossless recall snippets"),
)


def add_memory_cli_args(parser: Any) -> None:
    """Register shared --memory-mode and working-memory ablation CLI flags."""
    parser.add_argument(
        "--memory-mode",
        choices=list(VALID_MEMORY_MODES),
        help="Select context memory mode: recent (sliding window) or working (inhibitory C2F)",
    )
    parser.add_argument(
        "--memory-schema",
        choices=list(VALID_MEMORY_SCHEMAS),
        help="Select self_memory prompt schema: v2 (4-line), v3 (Status/Entities/RuledOut), or v3_1 (Status[target+holding]/Entities/Checked)",
    )
    for flag, _attr, _key, help_text in _ABLATION_FLAGS:
        parser.add_argument(flag, action="store_true", help=help_text)


def apply_memory_cli_args(config: dict, args: Any) -> dict:
    """Apply parsed memory CLI overrides onto a config dict."""
    if getattr(args, "memory_mode", None) is not None:
        config["memory_mode"] = args.memory_mode
        if isinstance(config.get("memory"), dict):
            config["memory"]["mode"] = args.memory_mode
    if getattr(args, "memory_schema", None) is not None:
        config["memory_schema"] = args.memory_schema
        if isinstance(config.get("memory"), dict):
            config["memory"]["schema"] = args.memory_schema
    for _flag, attr, key, _help_text in _ABLATION_FLAGS:
        if getattr(args, attr, False):
            config[f"memory_{key}"] = False
            if isinstance(config.get("memory"), dict):
                config["memory"][key] = False
    return config


def parse_task_spec(task: str) -> TaskSpec:
    """Parse an ALFWorld task string into target object, receptacle, and subgoal transform."""
    normalized = " ".join(task.strip().rstrip(".").lower().split())

    m = _TASK_TWO_RE.match(normalized)
    if m:
        return TaskSpec(
            task_type="two",
            target_obj=m.group(1),
            target_recep=m.group(2),
            required_transform=None,
            appliance=None,
            target_count=2,
        )

    m = _TASK_TRANSFORM_RE.match(normalized)
    if m:
        transform = m.group(1)
        return TaskSpec(
            task_type=transform,
            target_obj=m.group(2),
            target_recep=m.group(3),
            required_transform=transform,
            appliance=_TRANSFORM_APPLIANCE[transform],
            target_count=1,
        )

    m = _TASK_PUT_RE.match(normalized)
    if m:
        adj, obj, recep = m.group(1), m.group(2), m.group(3)
        if adj:
            transform = _STATE_ADJ_MAP[adj]
            return TaskSpec(
                task_type=transform,
                target_obj=obj,
                target_recep=recep,
                required_transform=transform,
                appliance=_TRANSFORM_APPLIANCE[transform],
                target_count=1,
            )
        return TaskSpec(
            task_type="simple",
            target_obj=obj,
            target_recep=recep,
            required_transform=None,
            appliance=None,
            target_count=1,
        )

    m = _TASK_EXAMINE_RE.match(normalized) or _TASK_LOOK_AT_RE.match(normalized)
    if m:
        return TaskSpec(
            task_type="light",
            target_obj=m.group(1),
            target_recep=None,
            required_transform="light",
            appliance=m.group(2),
            target_count=1,
        )

    return TaskSpec(
        task_type="unknown",
        target_obj=None,
        target_recep=None,
        required_transform=None,
        appliance=None,
        target_count=1,
    )


def entity_type(entity_id: str) -> str:
    """Return the noun category of an entity ID (e.g. 'cabinet 6' -> 'cabinet')."""
    parts = entity_id.strip().lower().rsplit(" ", 1)
    return parts[0] if parts else ""


def _natural_entity_key(entity_id: str) -> tuple[str, int]:
    parts = entity_id.strip().lower().rsplit(" ", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return (parts[0], int(parts[1]))
    return (entity_id.strip().lower(), 0)


def parse_entity_list(text: str) -> list[str]:
    """Extract ordered entity IDs ('<name> <num>') from an ALFWorld 'you see ...' phrase."""
    cleaned = text.strip().rstrip(".")
    if not cleaned or cleaned.lower() == "nothing":
        return []
    seen: set[str] = set()
    entities: list[str] = []
    for match in _ENTITY_RE.finditer(cleaned):
        ent = match.group(1)
        if ent not in seen:
            seen.add(ent)
            entities.append(ent)
    return entities


def _extract_task_from_obs(observation: str) -> str:
    marker = "Your task is to:"
    if marker in observation:
        return observation.split(marker, maxsplit=1)[1].strip()
    return ""


def _truncate_snippet(text: str, max_chars: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def render_alfworld_prompt(
    task_description: str,
    step_count: int,
    history_length: int,
    action_history: str,
    current_observation: str,
    admissible_actions: str,
    working_memory: str = "",
) -> str:
    """Render the ALFWorld prompt, optionally embedding Working Memory."""
    if not working_memory:
        if step_count == 0 or history_length <= 0:
            return _ALFWORLD_TEMPLATE_NO_HIS.format(
                current_observation=current_observation,
                admissible_actions=admissible_actions,
            )
        return _ALFWORLD_TEMPLATE.format(
            task_description=task_description,
            step_count=step_count,
            history_length=history_length,
            action_history=action_history,
            current_step=step_count + 1,
            current_observation=current_observation,
            admissible_actions=admissible_actions,
        )

    if step_count == 0:
        return _ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=current_observation,
            admissible_actions=admissible_actions,
        )

    if history_length <= 0:
        return _WORKING_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            step_count=step_count,
            working_memory=working_memory,
            current_step=step_count + 1,
            current_observation=current_observation,
            admissible_actions=admissible_actions,
        )

    return _WORKING_TEMPLATE_WITH_HIS.format(
        task_description=task_description,
        step_count=step_count,
        history_length=history_length,
        action_history=action_history,
        working_memory=working_memory,
        current_step=step_count + 1,
        current_observation=current_observation,
        admissible_actions=admissible_actions,
    )


class WorkingMemoryEpisode:
    """Episode-level lossless store + inhibitory C2F state/stage tracker."""

    def __init__(self, history_length: int = 2, memory_config: MemoryConfig | None = None):
        self.history_length = history_length
        self.config = memory_config or MemoryConfig(mode="working")
        self.recent: deque[dict[str, str]] = deque(maxlen=max(0, history_length))
        self.raw_history: list[dict[str, Any]] = []
        self.initial_obs = ""
        self.previous_observation = ""
        self.step_count = 0
        self.task = ""
        self.task_spec = parse_task_spec("")
        self.room_receptacles: list[str] = []
        self.room_receptacle_set: set[str] = set()
        self.current_location: str | None = None
        self.holding: str | None = None
        self.recep_door: dict[str, str] = {}
        self.inspected: set[str] = set()
        self.recep_items: dict[str, list[str]] = {}
        self.recep_last_step: dict[str, int] = {}
        self.entity_locations: dict[str, tuple[str, int]] = {}
        self.object_states: dict[str, set[str]] = {}
        self.placed_targets: dict[str, tuple[str, int]] = {}
        self.failed_actions_by_loc: dict[str, list[str]] = {}
        self.invalid_receptacles: list[str] = []

    def reset(self, initial_observation: str, task: str | None = None) -> None:
        self.recent = deque(maxlen=max(0, self.history_length))
        self.raw_history = []
        self.initial_obs = initial_observation
        self.previous_observation = initial_observation
        self.step_count = 0
        resolved_task = task if task is not None else _extract_task_from_obs(initial_observation)
        self.task = resolved_task
        self.task_spec = parse_task_spec(resolved_task)
        self.room_receptacles = []
        self.room_receptacle_set = set()
        self.current_location = None
        self.holding = None
        self.recep_door = {}
        self.inspected = set()
        self.recep_items = {}
        self.recep_last_step = {}
        self.entity_locations = {}
        self.object_states = {}
        self.placed_targets = {}
        self.failed_actions_by_loc = {}
        self.invalid_receptacles = []
        self._parse_room_receptacles(initial_observation)

    def _parse_room_receptacles(self, observation: str) -> None:
        match = _ROOM_AROUND_RE.search(observation)
        if not match:
            return
        entities = sorted(parse_entity_list(match.group(1)), key=_natural_entity_key)
        self.room_receptacles = entities
        self.room_receptacle_set = set(entities)

    def _clear_failures_at(self, location: str | None) -> None:
        key = location or "start"
        self.failed_actions_by_loc.pop(key, None)

    def _record_receptacle_items(self, recep: str, items_text: str, mark_inspected: bool = True) -> None:
        items = parse_entity_list(items_text)
        old_items = self.recep_items.get(recep, [])
        item_set = set(items)
        for old_item in old_items:
            if old_item not in item_set:
                loc_entry = self.entity_locations.get(old_item)
                if loc_entry is not None and loc_entry[0] == recep:
                    del self.entity_locations[old_item]
        self.recep_items[recep] = items
        if mark_inspected:
            self.inspected.add(recep)
        self.recep_last_step[recep] = self.step_count
        for item in items:
            self.entity_locations[item] = (recep, self.step_count)

    def _record_failure(self, action: str) -> None:
        norm_act = " ".join(action.strip().lower().split())
        if not norm_act:
            return
        is_nonexistent = False
        m = _RECEP_ACTION_RE.match(norm_act)
        if m and self.room_receptacle_set:
            target = m.group(1)
            if target not in self.room_receptacle_set:
                is_nonexistent = True
                if target not in self.invalid_receptacles:
                    self.invalid_receptacles.append(target)
        if not is_nonexistent:
            loc_key = self.current_location or "start"
            bucket = self.failed_actions_by_loc.setdefault(loc_key, [])
            if norm_act not in bucket:
                bucket.append(norm_act)

    def _parse_observation(self, action: str, next_observation: str) -> None:
        obs = next_observation.strip()
        if not obs:
            return
        if obs == "Nothing happens.":
            self._record_failure(action)
            return

        if not self.room_receptacles:
            self._parse_room_receptacles(obs)

        m = _ARRIVE_RE.match(obs)
        if m:
            recep, rest = m.group(1), (m.group(2) or "").strip()
            self.current_location = recep
            self.recep_last_step[recep] = self.step_count
            if rest:
                m_closed = _CLOSED_ONLY_RE.match(rest)
                m_open = _OPEN_SEE_RE.match(rest)
                m_on = _ON_SEE_RE.match(rest)
                if m_closed:
                    self.recep_door[m_closed.group(1)] = "closed"
                elif m_open:
                    self.recep_door[m_open.group(1)] = "open"
                    self._record_receptacle_items(m_open.group(1), m_open.group(2))
                elif m_on:
                    self._record_receptacle_items(m_on.group(1), m_on.group(2))
            return

        m = _OPEN_RE.match(obs)
        if m:
            recep, items_text = m.group(1), m.group(2)
            self.current_location = recep
            self.recep_door[recep] = "open"
            self._clear_failures_at(recep)
            self._record_receptacle_items(recep, items_text)
            return

        m = _CLOSE_RE.match(obs)
        if m:
            recep = m.group(1)
            self.recep_door[recep] = "closed"
            self.recep_last_step[recep] = self.step_count
            self._clear_failures_at(recep)
            return

        m = _TAKE_RE.match(obs)
        if m:
            obj, recep = m.group(1), m.group(2)
            self.holding = obj
            if recep in self.recep_items:
                self.recep_items[recep] = [x for x in self.recep_items[recep] if x != obj]
            self.entity_locations[obj] = ("holding", self.step_count)
            self.placed_targets.pop(obj, None)
            self._clear_failures_at(self.current_location)
            return

        m = _MOVE_RE.match(obs)
        if m:
            obj, recep = m.group(1), m.group(2)
            self.holding = None
            items = self.recep_items.setdefault(recep, [])
            if obj not in items:
                items.append(obj)
            self.entity_locations[obj] = (recep, self.step_count)
            self._clear_failures_at(self.current_location)
            if (
                self.task_spec.target_obj
                and entity_type(obj) == self.task_spec.target_obj
                and self.task_spec.target_recep
                and entity_type(recep) == self.task_spec.target_recep
            ):
                req = self.task_spec.required_transform
                if req not in {"clean", "heat", "cool"} or req in self.object_states.get(obj, set()):
                    self.placed_targets[obj] = (recep, self.step_count)
            return

        m = _TRANSFORM_RE.match(obs)
        if m:
            transform, obj, recep = m.group(1), m.group(2), m.group(3)
            self.object_states.setdefault(obj, set()).add(transform)
            self.recep_last_step[recep] = self.step_count
            self._clear_failures_at(self.current_location)
            return

        m = _TURN_ON_RE.match(obs)
        if m:
            self._clear_failures_at(self.current_location)
            return

        m = _ON_SEE_RE.match(obs)
        if m:
            self._record_receptacle_items(m.group(1), m.group(2))
            return

        m = _OPEN_SEE_RE.match(obs)
        if m:
            recep, items_text = m.group(1), m.group(2)
            self.recep_door[recep] = "open"
            self._record_receptacle_items(recep, items_text)
            return

        m = _CLOSED_ONLY_RE.match(obs)
        if m:
            self.recep_door[m.group(1)] = "closed"
            return

        m = _FACING_RE.match(obs)
        if m:
            recep = m.group(1)
            self.current_location = recep
            items = parse_entity_list(m.group(3))
            if items:
                for item in items:
                    self.entity_locations[item] = (recep, self.step_count)
            return

        m = _NORMAL_EXAM_RE.match(obs)
        if m:
            obj = m.group(1)
            for item in parse_entity_list(m.group(2)):
                self.entity_locations[item] = (obj, self.step_count)
            return

        m = _STATE_EXAM_RE.match(obs)
        if m:
            mapped = _STATE_ADJ_MAP[m.group(1)]
            self.object_states.setdefault(m.group(2), set()).add(mapped)
            return

        m = _CARRY_RE.match(obs)
        if m:
            self.holding = m.group(1)
            self.entity_locations[self.holding] = ("holding", self.step_count)
            return

        if obs == "You are not carrying anything.":
            self.holding = None

    def update(self, action: str, next_observation: str) -> None:
        self.step_count += 1
        self.raw_history.append({
            "step": self.step_count,
            "pre_obs": self.previous_observation,
            "action": action,
            "post_obs": next_observation,
        })
        self.recent.append({
            "observation": self.previous_observation,
            "action": action,
        })
        self.previous_observation = next_observation
        self._parse_observation(action, next_observation)

    def get_recent_context(self) -> dict[str, Any]:
        start = self.step_count - len(self.recent) + 1
        lines = [
            f"[Observation {number}: '{record['observation']}', Action {number}: '{record['action']}']"
            for number, record in enumerate(self.recent, start=start)
        ]
        return {
            "action_history": "\n".join(lines),
            "history_length": len(self.recent),
            "step_count": self.step_count,
        }

    def _infer_stage(self) -> str:
        if self.holding and self.task_spec.target_obj:
            if entity_type(self.holding) == self.task_spec.target_obj:
                req = self.task_spec.required_transform
                if req in {"clean", "heat", "cool"} and req not in self.object_states.get(self.holding, set()):
                    return "TRANSFORM"
                if req == "light":
                    return "TRANSFORM"
                return "PLACE"
        return "SEARCH"

    def _is_outside_recent(self, obs_step: int) -> bool:
        return obs_step > 0 and obs_step < (self.step_count - self.history_length)

    def _get_c2f_snippet(self, obs_step: int) -> str | None:
        if not (1 <= obs_step <= len(self.raw_history)):
            return None
        return _truncate_snippet(self.raw_history[obs_step - 1]["post_obs"])

    def _closed_unopened_receptacles(self) -> list[str]:
        closed: list[str] = []
        seen: set[str] = set()
        for r in self.room_receptacles:
            if self.recep_door.get(r) == "closed" and r not in self.inspected:
                closed.append(r)
                seen.add(r)
        for r, st in self.recep_door.items():
            if st == "closed" and r not in self.inspected and r not in seen:
                closed.append(r)
                seen.add(r)
        return closed

    def _unvisited_receptacles(self) -> list[str]:
        return [
            r
            for r in self.room_receptacles
            if r not in self.inspected and self.recep_door.get(r) != "closed"
        ]

    def _matching_receptacles(self, rtype: str | None) -> list[str]:
        if not rtype:
            return []
        matches = [r for r in self.room_receptacles if entity_type(r) == rtype]
        if matches:
            return matches
        extras = sorted(
            (r for r in self.recep_last_step if entity_type(r) == rtype),
            key=_natural_entity_key,
        )
        return extras

    def _format_recep_status(self, recep: str) -> str:
        if recep in self.recep_door:
            door = self.recep_door[recep]
        elif recep in self.inspected:
            door = "visited"
        else:
            door = "unvisited"
        step = self.recep_last_step.get(recep)
        if step is not None:
            return f"{recep} ({door}, step {step})"
        return f"{recep} ({door})"

    def _find_spotted_targets(self) -> list[tuple[str, str, int]]:
        if not self.task_spec.target_obj:
            return []
        found = []
        for ent, (loc, step) in self.entity_locations.items():
            if (
                entity_type(ent) == self.task_spec.target_obj
                and ent != self.holding
                and ent not in self.placed_targets
                and loc != "holding"
            ):
                found.append((ent, loc, step))
        found.sort(key=lambda item: (-item[2], _natural_entity_key(item[0])))
        return found

    def _find_appliance_locations(self) -> list[tuple[str, str, int]]:
        app = self.task_spec.appliance
        if not app:
            return []
        found = []
        for ent, (loc, step) in self.entity_locations.items():
            if entity_type(ent) == app and loc != "holding":
                found.append((ent, loc, step))
        found.sort(key=lambda item: (-item[2], _natural_entity_key(item[0])))
        return found

    def _append_recall_steps(
        self,
        steps: list[int],
        lines: list[str],
        recalled_steps: set[int],
    ) -> None:
        if not self.config.enable_c2f_recall or self.config.max_c2f_snippets <= 0:
            return
        for step in steps:
            if len(recalled_steps) >= self.config.max_c2f_snippets:
                break
            if step in recalled_steps or not self._is_outside_recent(step):
                continue
            snippet = self._get_c2f_snippet(step)
            if snippet:
                recalled_steps.add(step)
                lines.append(f"- [Recall step {step}: {snippet}]")

    def render(self) -> str:
        """Render the compact, ablatable Working Memory block for the current step."""
        if self.step_count == 0:
            return ""

        cfg = self.config
        stage = self._infer_stage()
        lines: list[str] = []
        recalled_steps: set[int] = set()

        if cfg.enable_state_tracking:
            loc_desc = self.current_location or "middle of room"
            if self.holding:
                states = sorted(_STATE_LABEL[s] for s in self.object_states.get(self.holding, set()) if s in _STATE_LABEL)
                state_tag = f" [{', '.join(states)}]" if states else ""
                if self.task_spec.target_obj and entity_type(self.holding) != self.task_spec.target_obj:
                    hold_desc = f"{self.holding}{state_tag} (NOT target {self.task_spec.target_obj}; put it down to free hands)"
                else:
                    hold_desc = f"{self.holding}{state_tag}"
            else:
                hold_desc = "none"
            lines.append(f"- Location: {loc_desc} | Holding: {hold_desc}")

            if self.placed_targets:
                placed_entries = [
                    f"{obj} in {recep} (step {step})"
                    for obj, (recep, step) in self.placed_targets.items()
                ]
                distinct_receps = {recep for recep, _ in self.placed_targets.values()}
                if self.task_spec.task_type == "two" and len(self.placed_targets) >= 2 and len(distinct_receps) > 1:
                    lines.append(
                        "- Placed targets (WARNING: in different receptacles; consolidate into one): "
                        + ", ".join(placed_entries)
                    )
                else:
                    lines.append(
                        "- Placed targets (already done, do not take back): "
                        + ", ".join(placed_entries)
                    )

        show_search_info = (not cfg.enable_stage_routing) or (stage == "SEARCH")
        show_transform_info = (not cfg.enable_stage_routing) or (stage == "TRANSFORM")
        show_place_info = (not cfg.enable_stage_routing) or (stage == "PLACE")

        need_frontier_for_desklamp = (
            stage == "TRANSFORM"
            and self.task_spec.appliance == "desklamp"
            and not self._find_appliance_locations()
            and not self._matching_receptacles("desklamp")
        )
        show_frontier = cfg.enable_frontier and (show_search_info or need_frontier_for_desklamp)

        if cfg.enable_state_tracking and show_search_info:
            spotted = self._find_spotted_targets()
            if spotted:
                lines.append(
                    "- Known target sightings: "
                    + ", ".join(f"{ent} at {loc} (step {step})" for ent, loc, step in spotted)
                )
                self._append_recall_steps([step for _, _, step in spotted], lines, recalled_steps)

        if cfg.enable_state_tracking and show_transform_info and self.task_spec.appliance:
            if self.task_spec.appliance == "desklamp":
                app_locs = self._find_appliance_locations()
                app_receps = self._matching_receptacles("desklamp")
                if app_locs:
                    lines.append(
                        "- Needed appliance (seen): "
                        + ", ".join(f"{ent} at {loc} (step {step})" for ent, loc, step in app_locs)
                    )
                    self._append_recall_steps([step for _, _, step in app_locs], lines, recalled_steps)
                elif app_receps:
                    lines.append(
                        "- Needed appliance: "
                        + ", ".join(self._format_recep_status(r) for r in app_receps)
                    )
                    self._append_recall_steps(
                        [self.recep_last_step[r] for r in app_receps if r in self.recep_last_step],
                        lines,
                        recalled_steps,
                    )
                else:
                    lines.append("- Needed appliance: desklamp (not seen yet)")
            else:
                app_receps = self._matching_receptacles(self.task_spec.appliance)
                if app_receps:
                    lines.append(
                        "- Needed appliance: "
                        + ", ".join(self._format_recep_status(r) for r in app_receps)
                    )
                    self._append_recall_steps(
                        [self.recep_last_step[r] for r in app_receps if r in self.recep_last_step],
                        lines,
                        recalled_steps,
                    )

        if cfg.enable_state_tracking and show_place_info and self.task_spec.target_recep:
            if self.task_spec.task_type == "two" and len(self.placed_targets) == 1:
                first_recep = next(iter(self.placed_targets.values()))[0]
                lines.append(
                    f"- Target receptacle (MUST match first placement): {self._format_recep_status(first_recep)}"
                )
                if first_recep in self.recep_last_step:
                    self._append_recall_steps([self.recep_last_step[first_recep]], lines, recalled_steps)
            else:
                target_receps = self._matching_receptacles(self.task_spec.target_recep)
                if target_receps:
                    lines.append(
                        "- Target receptacle(s): "
                        + ", ".join(self._format_recep_status(r) for r in target_receps)
                    )
                    self._append_recall_steps(
                        [self.recep_last_step[r] for r in target_receps if r in self.recep_last_step],
                        lines,
                        recalled_steps,
                    )

        if show_frontier:
            closed_unopened = self._closed_unopened_receptacles()
            unvisited = self._unvisited_receptacles()
            if closed_unopened:
                shown_closed = closed_unopened[: cfg.max_frontier_items]
                extra_c = len(closed_unopened) - len(shown_closed)
                suffix_c = f" (+{extra_c} more)" if extra_c > 0 else ""
                lines.append(f"- Closed (not opened yet): {', '.join(shown_closed)}{suffix_c}")
            if unvisited:
                shown_unv = unvisited[: cfg.max_frontier_items]
                extra_u = len(unvisited) - len(shown_unv)
                suffix_u = f" (+{extra_u} more)" if extra_u > 0 else ""
                lines.append(f"- Unvisited receptacles: {', '.join(shown_unv)}{suffix_u}")
            if self.inspected or closed_unopened or unvisited:
                lines.append(f"- Checked/inhibited receptacles: {len(self.inspected)}")

        if cfg.enable_failure_inhibition:
            loc_key = self.current_location or "start"
            failed = self.failed_actions_by_loc.get(loc_key, [])
            if failed:
                lines.append(f"- Avoid (failed here): {'; '.join(failed[-5:])}")
            if self.invalid_receptacles:
                lines.append(f"- Nonexistent IDs (never use): {', '.join(self.invalid_receptacles[:5])}")

        if not lines:
            return ""

        header = f"Working Memory (Stage: {stage}):" if cfg.enable_stage_routing else "Working Memory:"
        return "\n".join([header, *lines])

    def render_compact_self_memory(self) -> str:
        """Render a compact, Markov-sufficient state snapshot for offline SFT teacher targets."""
        stage = self._infer_stage()
        loc = self.current_location or "start"
        if self.holding:
            states = sorted(_STATE_LABEL[s] for s in self.object_states.get(self.holding, set()) if s in _STATE_LABEL)
            state_tag = f" [{', '.join(states)}]" if states else ""
            hold_str = f"{self.holding}{state_tag}"
        else:
            hold_str = "none"

        line1 = f"Stage: {stage} | Loc: {loc} | Hold: {hold_str}"
        if self.task_spec.target_count > 1 or self.placed_targets:
            placed_list = ", ".join(f"{obj}@{recep}" for obj, (recep, _) in self.placed_targets.items())
            placed_suffix = f" ({placed_list})" if placed_list else ""
            line1 += f" | Placed: {len(self.placed_targets)}/{self.task_spec.target_count}{placed_suffix}"

        lines = [line1]

        key_parts: list[str] = []
        app = self.task_spec.appliance
        if app:
            if app == "desklamp":
                app_locs = self._find_appliance_locations()
                if app_locs:
                    key_parts.append("lamp: " + ", ".join(f"{ent}@{loc_}" for ent, loc_, _ in app_locs))
                else:
                    app_receps = self._matching_receptacles("desklamp")
                    if app_receps:
                        key_parts.append("lamp: " + ", ".join(app_receps))
            else:
                app_receps = self._matching_receptacles(app)
                if app_receps:
                    def _short_recep(r: str) -> str:
                        door = self.recep_door.get(r)
                        return f"{r} ({door})" if door else r
                    key_parts.append(f"{app}: " + ", ".join(_short_recep(r) for r in app_receps))

        if self.task_spec.target_recep:
            if self.task_spec.task_type == "two" and len(self.placed_targets) == 1:
                first_recep = next(iter(self.placed_targets.values()))[0]
                key_parts.append(f"dest (match): {first_recep}")
            else:
                t_receps = self._matching_receptacles(self.task_spec.target_recep)
                if t_receps:
                    key_parts.append("dest: " + ", ".join(t_receps))

        if key_parts:
            lines.append("Key locs: " + "; ".join(key_parts))

        spotted = self._find_spotted_targets()
        if spotted:
            lines.append("Seen: " + ", ".join(f"{ent} @ {loc_}" for ent, loc_, _ in spotted))

        holding_is_target = bool(
            self.holding and self.task_spec.target_obj and entity_type(self.holding) == self.task_spec.target_obj
        )
        known_available = len(self.placed_targets) + (1 if holding_is_target else 0) + len(spotted)
        need_desklamp_search = (
            self.task_spec.required_transform == "light"
            and self.task_spec.appliance == "desklamp"
            and not self._find_appliance_locations()
            and not self._matching_receptacles("desklamp")
        )
        still_need_search = (known_available < self.task_spec.target_count) or need_desklamp_search

        if still_need_search:
            closed_unopened = self._closed_unopened_receptacles()
            unvisited = self._unvisited_receptacles()
            if closed_unopened:
                lines.append("Closed: " + ", ".join(closed_unopened))
            if unvisited:
                lines.append("Unvisited: " + ", ".join(unvisited))

        return "\n".join(lines)


class WorkingMemoryContext:
    """Context provider compatible with agent.py and sft/prepare_data.py."""

    def __init__(self, history_length: int = 2, memory_config: MemoryConfig | None = None):
        self.history_length = history_length
        self.memory_config = memory_config or MemoryConfig(mode="working")
        self.episode = WorkingMemoryEpisode(history_length=history_length, memory_config=self.memory_config)

    def reset(self, state: dict) -> None:
        self.episode.reset(state["observation"], task=state.get("task"))

    def update(self, transition: dict, state: dict) -> None:
        self.episode.update(transition["action"], state["observation"])

    def get_context(self) -> dict[str, Any]:
        ctx = self.episode.get_recent_context()
        ctx["working_memory"] = self.episode.render()
        return ctx


class WorkingMemoryBatch(BaseMemory):
    """Batched working memory manager compatible with AlfWorldEnvironmentManager."""

    def __init__(self, memory_config: MemoryConfig | None = None, history_length: int = 2):
        self.memory_config = memory_config or MemoryConfig(mode="working")
        self.history_length = history_length
        self._episodes: list[WorkingMemoryEpisode] = []
        self._data: list[list[dict[str, Any]]] | None = None
        self.keys: list[str] | None = None
        self.batch_size = 0

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, idx: int) -> list[dict[str, Any]]:
        assert self._data is not None
        return self._data[idx]

    def reset(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.keys = None
        self._data = [[] for _ in range(batch_size)]
        self._episodes = [
            WorkingMemoryEpisode(history_length=self.history_length, memory_config=self.memory_config)
            for _ in range(batch_size)
        ]

    def observe_initial(self, text_obs: List[str], tasks: List[str] | None = None) -> None:
        for i, obs in enumerate(text_obs):
            task = tasks[i] if tasks is not None else None
            self._episodes[i].reset(obs, task=task)

    def store(self, record: Dict[str, List[Any]]) -> None:
        if self._data is None:
            raise RuntimeError("WorkingMemoryBatch.reset must be called before store")
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())
        next_obs_list = record.get("next_obs")
        for env_idx in range(self.batch_size):
            entry = {k: record[k][env_idx] for k in self.keys}
            self._data[env_idx].append(entry)
            if next_obs_list is not None:
                self._episodes[env_idx].update(record["action"][env_idx], next_obs_list[env_idx])

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
    ) -> Tuple[List[str], List[int], List[str]]:
        assert self._data is not None
        memory_contexts, valid_lengths, working_memories = [], [], []
        for env_idx in range(self.batch_size):
            ep = self._episodes[env_idx]
            ep.history_length = history_length
            if history_length <= 0:
                recent = []
            else:
                recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len
            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                lines.append(
                    f"[Observation {step_num}: '{rec[obs_key]}', Action {step_num}: '{rec[action_key]}']"
                )
            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)
            working_memories.append(ep.render())
        return memory_contexts, valid_lengths, working_memories
