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

from functools import partial
import os
import random
import re
from typing import List

from omegaconf import OmegaConf

from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.prompts import (
    ALFWORLD_TEMPLATE,
    ALFWORLD_TEMPLATE_NO_HIS,
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
    render_webshop_self_memory_prompt,
)
from agent_system.memory import (
    MemoryConfig,
    SelfMemoryBatch,
    SimpleMemory,
    WorkingMemoryBatch,
    render_alfworld_prompt,
    render_self_memory_prompt,
)


_NO_EFFECT_WORDS = frozenset({"invalid", "error", "failed", "unable", "cannot", "unknown", "impossible"})
_NO_EFFECT_PHRASES = ("nothing happens", "nothing happened", "nothing to ", "no effect")


def _is_no_effect_or_repeat(prev_obs: str, next_obs: str, action: str, prev_action: str) -> bool:
    """Domain-agnostic check for no-effect transitions or immediate repeated actions."""
    prev_norm = " ".join((prev_obs or "").strip().lower().split())
    next_norm = " ".join((next_obs or "").strip().lower().split())
    act_norm = " ".join((action or "").strip().lower().split())
    if act_norm and act_norm == prev_action:
        return True
    if not next_norm or next_norm == prev_norm:
        return True
    words = re.findall(r"[a-z]+", next_norm)
    if len(words) <= 8 and (
        any(w in _NO_EFFECT_WORDS for w in words)
        or any(p in next_norm for p in _NO_EFFECT_PHRASES)
    ):
        return True
    return False


def parse_gamefile(infos):
    return [info.get("extra.gamefile") for info in infos]


def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        infos[i]["extra.gamefile"] = gamefile[i] if "extra.gamefile" in infos[i] else None
    return infos


def _env_memory_config(env_cfg) -> MemoryConfig:
    def _get(name: str, default):
        if isinstance(env_cfg, dict):
            return env_cfg.get(name, default)
        return getattr(env_cfg, name, default)

    mode = str(_get("memory_mode", "recent")).lower()
    if mode not in ("recent", "working", "self_memory"):
        raise ValueError(f"Unsupported env.memory_mode: {mode!r}")
    schema = str(_get("memory_schema", "v2")).lower()
    if schema not in ("v2", "v3", "v3_1", "webshop_v3_1"):
        raise ValueError(f"Unsupported env.memory_schema: {schema!r}")
    return MemoryConfig(
        mode=mode,
        schema=schema,
        enable_frontier=bool(_get("memory_enable_frontier", True)),
        enable_state_tracking=bool(_get("memory_enable_state_tracking", True)),
        enable_failure_inhibition=bool(_get("memory_enable_failure_inhibition", True)),
        enable_stage_routing=bool(_get("memory_enable_stage_routing", True)),
        enable_c2f_recall=bool(_get("memory_enable_c2f_recall", True)),
    )


class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config, is_train: bool = False):
        self.is_train = bool(is_train)
        drop_prob = float(
            config.env.get("memory_drop_history_prob", 0.0)
            if isinstance(config.env, dict)
            else getattr(config.env, "memory_drop_history_prob", 0.0)
        )
        self.memory_drop_history_prob = max(0.0, min(1.0, drop_prob))
        seed_val = int(
            config.env.get("seed", 0)
            if isinstance(config.env, dict)
            else getattr(config.env, "seed", 0)
        )
        self._drop_rng = random.Random(seed_val + 777)
        self._last_history_dropped: list[bool] = []
        self.memory_config = _env_memory_config(config.env)
        if self.memory_config.mode == "working":
            history_len = config.env["history_length"] if isinstance(config.env, dict) else config.env.history_length
            self.memory = WorkingMemoryBatch(self.memory_config, history_length=history_len)
        elif self.memory_config.mode == "self_memory":
            history_len = config.env["history_length"] if isinstance(config.env, dict) else config.env.history_length
            self.memory = SelfMemoryBatch(history_length=history_len, schema=self.memory_config.schema)
        else:
            self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        self.memory.reset(batch_size=len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        self._prev_actions = [""] * len(text_obs)
        self.extract_task(text_obs)
        if isinstance(self.memory, (WorkingMemoryBatch, SelfMemoryBatch)):
            self.memory.observe_initial(text_obs, self.tasks)

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        prev_mems = [""] * len(text_obs)
        return {
            "text": full_text_obs,
            "image": image_obs,
            "anchor": text_obs,
            "prev_memory": prev_mems,
            "prev_action": [""] * len(text_obs),
            "history_dropped": list(self._last_history_dropped),
        }, infos

    def step(self, text_actions: List[str]):
        # Preserve raw <memory>...</memory> tags before projection_f mutates text_actions in place.
        raw_responses = list(text_actions)
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        if isinstance(self.memory, WorkingMemoryBatch):
            self.memory.store({"text_obs": self.pre_text_obs, "action": actions, "next_obs": text_obs})
        elif isinstance(self.memory, SelfMemoryBatch):
            self.memory.store(
                {
                    "text_obs": self.pre_text_obs,
                    "action": actions,
                    "next_obs": text_obs,
                    "raw_response": raw_responses,
                }
            )
        else:
            self.memory.store({"text_obs": self.pre_text_obs, "action": actions})
        prev_obs_snapshot = self.pre_text_obs
        prev_actions_snapshot = getattr(self, "_prev_actions", [""] * len(actions))
        self.pre_text_obs = text_obs
        self._prev_actions = [" ".join((a or "").strip().lower().split()) for a in actions]

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
            info["is_memory_valid"] = to_numpy(
                int(self.memory._episodes[i].last_memory_valid)
                if isinstance(self.memory, SelfMemoryBatch)
                else 1
            )
            obs_i_low = str(text_obs[i] or "").lower()
            act_i_norm = " ".join((actions[i] or "").strip().lower().split())
            opt_changed = False
            if "[sep] buy now" in obs_i_low:
                m_cl = re.match(r"^click\[(.*)\]$", act_i_norm)
                cl_arg = " ".join(m_cl.group(1).strip().split()) if m_cl else ""
                if cl_arg and re.match(r"^b[a-z0-9]{9}$", cl_arg):
                    self._ws_item_selected[i] = {}
                    self._ws_on_item[i] = True
                elif self._ws_on_item[i] and cl_arg:
                    clickables_i = {
                        " ".join(str(c).strip().lower().split())
                        for c in (info.get("available_actions", {}) or {}).get("clickables", [])
                    }
                    nav_set = {"back to search", "< prev", "description", "features", "reviews", "attributes", "buy now", "search"}
                    if cl_arg in clickables_i and cl_arg not in nav_set:
                        # Group inference from `[SEP]` tokens between `< Prev` and `Price:`
                        raw_pts = [" ".join(p.strip().lower().split()) for p in str(text_obs[i] or "").split("[SEP]")]
                        grp = f"opt_{cl_arg}"
                        try:
                            p_i = raw_pts.index("< prev")
                            pr_i = next(idx_p for idx_p, s_p in enumerate(raw_pts) if s_p.startswith("price:"))
                            cur_g = "option"
                            known_hdrs = {"color", "fit type", "flavor", "flavor name", "item shape", "number of items", "pattern name", "scent", "size", "style"}
                            for tk in raw_pts[p_i + 1 : pr_i - 1]:
                                if tk in known_hdrs and tk not in clickables_i:
                                    cur_g = tk
                                elif tk == cl_arg:
                                    grp = cur_g
                                    break
                        except Exception:
                            pass
                        if self._ws_item_selected[i].get(grp) != cl_arg:
                            self._ws_item_selected[i][grp] = cl_arg
                            opt_changed = True
                self._ws_on_item[i] = True
            elif "total results:" in obs_i_low or ("[sep] search" in obs_i_low and "back to search" not in obs_i_low) or "thank you for shopping" in obs_i_low:
                self._ws_item_selected[i] = {}
                self._ws_on_item[i] = False

            no_eff = (
                False
                if (bool(valids[i]) and opt_changed)
                else _is_no_effect_or_repeat(prev_obs_snapshot[i], text_obs[i], actions[i], prev_actions_snapshot[i])
            )
            info["is_no_effect"] = to_numpy(no_eff)
            info["executed_action"] = str(actions[i])

        next_observations = {
            "text": full_text_obs,
            "image": image_obs,
            "anchor": text_obs,
            "prev_memory": (
                [self.memory._episodes[i].render() for i in range(len(text_obs))]
                if isinstance(self.memory, SelfMemoryBatch)
                else [""] * len(text_obs)
            ),
            "prev_action": list(actions),
            "history_dropped": list(self._last_history_dropped),
        }
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find("Your task is to: ")
            if task_start != -1:
                self.tasks.append(obs[task_start + len("Your task is to: "):].strip())
            else:
                raise ValueError("Task description not found in text observation.")

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False) -> List[str]:
        postprocess_text_obs = []
        history_len = (
            self.config.env["history_length"]
            if isinstance(self.config.env, dict)
            else self.config.env.history_length
        )
        working_memories = None
        if not init:
            if isinstance(self.memory, (WorkingMemoryBatch, SelfMemoryBatch)):
                memory_contexts, valid_lens, working_memories = self.memory.fetch(
                    history_len,
                    obs_key="text_obs",
                    action_key="action",
                )
            elif history_len > 0:
                memory_contexts, valid_lens = self.memory.fetch(
                    history_len,
                    obs_key="text_obs",
                    action_key="action",
                )

        is_self_memory = isinstance(self.memory, SelfMemoryBatch)
        dropped_flags: list[bool] = []
        for i in range(len(text_obs)):
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != "help")
            wm_text = working_memories[i] if working_memories is not None else ""
            drop_hist = False
            if is_self_memory:
                drop_hist = (
                    self.is_train
                    and not init
                    and self.memory_drop_history_prob > 0.0
                    and len(self.memory[i]) >= 2
                    and bool(wm_text.strip())
                    and self._drop_rng.random() < self.memory_drop_history_prob
                )
                obs = render_self_memory_prompt(
                    task_description=self.tasks[i],
                    step_count=0 if init else len(self.memory[i]),
                    history_length=0 if (init or drop_hist) else valid_lens[i],
                    action_history="" if (init or drop_hist) else memory_contexts[i],
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                    previous_memory="" if init else wm_text,
                    schema=self.memory_config.schema,
                )
            elif wm_text:
                obs = render_alfworld_prompt(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                    working_memory=wm_text,
                )
            elif init or history_len <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions,
                )
            dropped_flags.append(bool(drop_hist))
            postprocess_text_obs.append(obs)
        self._last_history_dropped = dropped_flags
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item["active_masks"]:
                info = total_infos[batch_idx][i]
                won_value = float(info["won"])
                success["success_rate"].append(won_value)
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


def _extract_webshop_task(obs: str) -> str:
    """Extract shopping goal text from a WebShop observation."""
    txt = str(obs or "")
    m = re.search(r"Instruction:\s*(?:\[SEP\]\s*)?(.*?)(?:\s*\[SEP\]\s*(?:Search|Back to Search)|$)", txt, re.DOTALL)
    if m is not None and m.group(1).strip():
        return m.group(1).strip()
    return txt.strip()


def _format_webshop_actions(avail: dict) -> str:
    """Format WebShop available actions dict into readable `'search[...]'` / `'click[...]'` list."""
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


class WebshopEnvironmentManager(EnvironmentManagerBase):
    """Domain-agnostic EnvironmentManager for WebShop supporting `recent` and `self_memory` modes."""

    def __init__(self, envs, projection_f, config, is_train: bool = False):
        self.is_train = bool(is_train)
        drop_prob = float(
            config.env.get("memory_drop_history_prob", 0.0)
            if isinstance(config.env, dict)
            else getattr(config.env, "memory_drop_history_prob", 0.0)
        )
        self.memory_drop_history_prob = max(0.0, min(1.0, drop_prob))
        seed_val = int(
            config.env.get("seed", 0)
            if isinstance(config.env, dict)
            else getattr(config.env, "seed", 0)
        )
        self._drop_rng = random.Random(seed_val + 777)
        self._last_history_dropped: list[bool] = []
        self.memory_config = _env_memory_config(config.env)
        history_len = config.env["history_length"] if isinstance(config.env, dict) else config.env.history_length
        if self.memory_config.mode == "self_memory":
            self.memory = SelfMemoryBatch(history_length=history_len, schema=self.memory_config.schema)
        else:
            self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs=None):
        text_obs, infos = self.envs.reset()
        self.memory.reset(batch_size=len(text_obs))
        self.tasks = [_extract_webshop_task(obs) for obs in text_obs]
        self.pre_text_obs = text_obs
        self._prev_actions = [""] * len(text_obs)
        self._ws_item_selected: list[dict[str, str]] = [{} for _ in range(len(text_obs))]
        self._ws_on_item: list[bool] = [False] * len(text_obs)
        if isinstance(self.memory, SelfMemoryBatch):
            self.memory.observe_initial(text_obs, self.tasks)

        avail_list = [info.get("available_actions", {}) for info in infos]
        full_text_obs = self.build_text_obs(text_obs, avail_list, init=True)
        prev_mems = [""] * len(text_obs)
        return {
            "text": full_text_obs,
            "image": None,
            "anchor": text_obs,
            "prev_memory": prev_mems,
            "prev_action": [""] * len(text_obs),
            "history_dropped": list(self._last_history_dropped),
        }, infos

    def step(self, text_actions: List[str]):
        raw_responses = list(text_actions)
        actions, valids = self.projection_f(text_actions)
        text_obs, rewards, dones, infos = self.envs.step(actions)
        if isinstance(self.memory, SelfMemoryBatch):
            self.memory.store(
                {
                    "text_obs": self.pre_text_obs,
                    "action": actions,
                    "next_obs": text_obs,
                    "raw_response": raw_responses,
                }
            )
        else:
            self.memory.store({"text_obs": self.pre_text_obs, "action": actions})

        prev_obs_snapshot = self.pre_text_obs
        prev_actions_snapshot = getattr(self, "_prev_actions", [""] * len(actions))
        self.pre_text_obs = text_obs
        self._prev_actions = [" ".join((a or "").strip().lower().split()) for a in actions]

        avail_list = [info.get("available_actions", {}) for info in infos]
        full_text_obs = self.build_text_obs(text_obs, avail_list, init=False)

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
            info["is_memory_valid"] = to_numpy(
                int(self.memory._episodes[i].last_memory_valid)
                if isinstance(self.memory, SelfMemoryBatch)
                else 1
            )
            obs_i_low = str(text_obs[i] or "").lower()
            act_i_norm = " ".join((actions[i] or "").strip().lower().split())
            opt_changed = False
            if "[sep] buy now" in obs_i_low:
                m_cl = re.match(r"^click\[(.*)\]$", act_i_norm)
                cl_arg = " ".join(m_cl.group(1).strip().split()) if m_cl else ""
                if cl_arg and re.match(r"^b[a-z0-9]{9}$", cl_arg):
                    self._ws_item_selected[i] = {}
                    self._ws_on_item[i] = True
                elif self._ws_on_item[i] and cl_arg:
                    clickables_i = {
                        " ".join(str(c).strip().lower().split())
                        for c in (info.get("available_actions", {}) or {}).get("clickables", [])
                    }
                    nav_set = {"back to search", "< prev", "description", "features", "reviews", "attributes", "buy now", "search"}
                    if cl_arg in clickables_i and cl_arg not in nav_set:
                        # Group inference from `[SEP]` tokens between `< Prev` and `Price:`
                        raw_pts = [" ".join(p.strip().lower().split()) for p in str(text_obs[i] or "").split("[SEP]")]
                        grp = f"opt_{cl_arg}"
                        try:
                            p_i = raw_pts.index("< prev")
                            pr_i = next(idx_p for idx_p, s_p in enumerate(raw_pts) if s_p.startswith("price:"))
                            cur_g = "option"
                            known_hdrs = {"color", "fit type", "flavor", "flavor name", "item shape", "number of items", "pattern name", "scent", "size", "style"}
                            for tk in raw_pts[p_i + 1 : pr_i - 1]:
                                if tk in known_hdrs and tk not in clickables_i:
                                    cur_g = tk
                                elif tk == cl_arg:
                                    grp = cur_g
                                    break
                        except Exception:
                            pass
                        if self._ws_item_selected[i].get(grp) != cl_arg:
                            self._ws_item_selected[i][grp] = cl_arg
                            opt_changed = True
                self._ws_on_item[i] = True
            elif "total results:" in obs_i_low or ("[sep] search" in obs_i_low and "back to search" not in obs_i_low) or "thank you for shopping" in obs_i_low:
                self._ws_item_selected[i] = {}
                self._ws_on_item[i] = False

            no_eff = (
                False
                if (bool(valids[i]) and opt_changed)
                else _is_no_effect_or_repeat(prev_obs_snapshot[i], text_obs[i], actions[i], prev_actions_snapshot[i])
            )
            info["is_no_effect"] = to_numpy(no_eff)
            info["executed_action"] = str(actions[i])

        next_observations = {
            "text": full_text_obs,
            "image": None,
            "anchor": text_obs,
            "prev_memory": (
                [self.memory._episodes[i].render() for i in range(len(text_obs))]
                if isinstance(self.memory, SelfMemoryBatch)
                else [""] * len(text_obs)
            ),
            "prev_action": list(actions),
            "history_dropped": list(self._last_history_dropped),
        }
        return next_observations, to_numpy(rewards), to_numpy(dones), infos

    def build_text_obs(self, text_obs: List[str], available_actions: List[dict], init: bool = False) -> List[str]:
        postprocess_text_obs = []
        history_len = (
            self.config.env["history_length"]
            if isinstance(self.config.env, dict)
            else self.config.env.history_length
        )
        working_memories = None
        if not init:
            if isinstance(self.memory, SelfMemoryBatch):
                memory_contexts, valid_lens, working_memories = self.memory.fetch(
                    history_len,
                    obs_key="text_obs",
                    action_key="action",
                )
            elif history_len > 0:
                memory_contexts, valid_lens = self.memory.fetch(
                    history_len,
                    obs_key="text_obs",
                    action_key="action",
                )

        is_self_memory = isinstance(self.memory, SelfMemoryBatch)
        dropped_flags: list[bool] = []
        for i in range(len(text_obs)):
            avail_str = _format_webshop_actions(available_actions[i] if i < len(available_actions) else {})
            drop_hist = False
            if is_self_memory:
                wm_text = working_memories[i] if working_memories is not None else ""
                drop_hist = (
                    self.is_train
                    and not init
                    and self.memory_drop_history_prob > 0.0
                    and len(self.memory[i]) >= 2
                    and bool(wm_text.strip())
                    and self._drop_rng.random() < self.memory_drop_history_prob
                )
                obs = render_webshop_self_memory_prompt(
                    task_description=self.tasks[i],
                    step_count=0 if init else len(self.memory[i]),
                    history_length=0 if (init or drop_hist) else valid_lens[i],
                    action_history="" if (init or drop_hist) else memory_contexts[i],
                    current_observation=text_obs[i],
                    available_actions=avail_str,
                    previous_memory="" if init else wm_text,
                    schema=self.memory_config.schema,
                )
            elif init or history_len <= 0:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    available_actions=avail_str,
                )
            else:
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=avail_str,
                )
            dropped_flags.append(bool(drop_hist))
            postprocess_text_obs.append(obs)
        self._last_history_dropped = dropped_flags
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item["active_masks"]:
                info = total_infos[batch_idx][i]
                won_value = float(info.get("won", False))
                score_value = float(info.get("task_score", 0.0))
                success["success_rate"].append(won_value)
                success["webshop_task_score"].append(score_value)
                success["webshop_score_ge_0.5"].append(float(score_value >= 0.5))
                success["webshop_score_ge_0.8"].append(float(score_value >= 0.8))
                return


def make_envs(config):
    """Create training and validation environments (`alfworld/AlfredTWEnv` or `webshop`)."""
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")

    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    mem_cfg = _env_memory_config(config.env)
    env_name = str(config.env.env_name)

    if env_name == "alfworld/AlfredTWEnv":
        alf_config_path = os.path.join(os.path.dirname(__file__), "env_package/alfworld/configs/config_tw.yaml")
        env_kwargs = {"eval_dataset": config.env.alfworld.eval_dataset}

        from agent_system.environments.env_package.alfworld import alfworld_projection, build_alfworld_envs

        train_envs = build_alfworld_envs(
            alf_config_path,
            config.env.seed,
            config.data.train_batch_size,
            group_n,
            is_train=True,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker,
        )
        val_envs = build_alfworld_envs(
            alf_config_path,
            config.env.seed + 1000,
            config.data.val_batch_size,
            1,
            is_train=False,
            env_kwargs=env_kwargs,
            resources_per_worker=resources_per_worker,
        )
        projection_f = partial(alfworld_projection, require_memory=(mem_cfg.mode == "self_memory"))
        envs = AlfWorldEnvironmentManager(train_envs, projection_f, config, is_train=True)
        val_envs = AlfWorldEnvironmentManager(val_envs, projection_f, config, is_train=False)
        return envs, val_envs

    if "webshop" in env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection

        val_split_name = str(config.env.get("webshop_val_split", "dev") or "dev")
        train_env_kwargs = {"observation_mode": "text", "num_products": None, "split_name": "train"}
        val_env_kwargs = {"observation_mode": "text", "num_products": None, "split_name": val_split_name}
        train_envs = build_webshop_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            resources_per_worker=resources_per_worker,
            is_train=True,
            env_kwargs=train_env_kwargs,
        )
        val_envs = build_webshop_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            resources_per_worker=resources_per_worker,
            is_train=False,
            env_kwargs=val_env_kwargs,
        )
        projection_f = partial(webshop_projection, require_memory=(mem_cfg.mode == "self_memory"))
        envs = WebshopEnvironmentManager(train_envs, projection_f, config, is_train=True)
        val_envs = WebshopEnvironmentManager(val_envs, projection_f, config, is_train=False)
        return envs, val_envs

    raise ValueError(f"Unsupported environment: {env_name}. Supported: alfworld/AlfredTWEnv, webshop.")
