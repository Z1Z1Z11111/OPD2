"""Counterfactual Memory-Branch Credit (CMBC) for domain-agnostic Self-Memory RL."""
from __future__ import annotations

from collections import Counter, defaultdict
import difflib
import importlib.util
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

import numpy as np
import torch
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask

from agent_system.memory.self_memory import SelfMemoryEpisode, render_self_memory_prompt, validate_memory_text
from verl.trainer.ppo.mem_branch import (
    MAX_MEMORY_CHARS,
    _get_copy_mask,
    build_branch_gen_batch,
    compute_token_diff_mask,
    extract_mem_text,
)
from verl.trainer.ppo.memory_credit import find_memory_token_span


def _get_default_alfworld_projection():
    try:
        from agent_system.environments.env_package.alfworld.projection import alfworld_projection

        return alfworld_projection
    except ModuleNotFoundError:
        proj_path = (
            Path(__file__).resolve().parents[3]
            / "agent_system"
            / "environments"
            / "env_package"
            / "alfworld"
            / "projection.py"
        )
        spec = importlib.util.spec_from_file_location("_cmbc_alfworld_projection", str(proj_path))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        return mod.alfworld_projection


_ACTION_TAG_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_WORD_TOK_RE = re.compile(r"[a-z0-9_]+")
_NO_EFFECT_PHRASE = "nothing happens"
_LINE_HEADER_RE = re.compile(r"(?im)^\s*(?:state|facts|checked|remaining|status|entities|ruledout)\s*:\s*")
_DIFF_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "and",
        "or",
        "for",
        "that",
        "this",
        "it",
        "my",
        "your",
        "i",
    }
)


def _norm_text(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def _extract_action_fallback(raw_response: str) -> str:
    m = _ACTION_TAG_RE.search(raw_response or "")
    return m.group(1).strip().lower() if m is not None else ""


def _task_from_observation(obs: str) -> str:
    txt = str(obs or "")
    marker = "Your task is to: "
    idx = txt.find(marker)
    if idx != -1:
        return txt[idx + len(marker) :].strip()
    return txt.strip()


def format_admissible_actions(admissible_commands: list[str]) -> str:
    """Format admissible commands identically to `AlfWorldEnvironmentManager`."""
    return "\n ".join(f"'{s}'" for s in admissible_commands if s != "help")


def compute_mem_diff_ratio(mem_a: str, mem_b: str) -> float:
    """Return word-level edit dissimilarity `1 - SequenceMatcher.ratio` in `[0, 1]`."""
    tok_a = _WORD_TOK_RE.findall((mem_a or "").lower())
    tok_b = _WORD_TOK_RE.findall((mem_b or "").lower())
    if not tok_a and not tok_b:
        return 0.0
    if not tok_a or not tok_b:
        return 1.0
    return float(1.0 - difflib.SequenceMatcher(None, tok_a, tok_b, autojunk=False).ratio())


def _levenshtein_le1(a: str, b: str) -> bool:
    """Return True iff Levenshtein edit distance between `a` and `b` is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _is_micro_word_variant(a: str, b: str) -> bool:
    """Detect trivial inflection/1-char spelling variants while never collapsing numbers/entities."""
    if a == b:
        return True
    if any(ch.isdigit() for ch in a) or any(ch.isdigit() for ch in b):
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 4:
        if long_ in (short + "s", short + "es", short + "d", short + "ed", short + "ing"):
            return True
        if short.endswith("e") and long_ == short[:-1] + "ing":
            return True
    if len(short) >= 5 and _levenshtein_le1(a, b):
        return True
    return False


def has_substantive_memory_diff(
    mem_a: str,
    mem_b: str,
    min_substantive_tokens: int = 1,
) -> tuple[bool, dict[str, Any]]:
    """Order-insensitive substantive diff check: blocks reorders/inflection noise, keeps single-fact edits."""
    seq_ratio = compute_mem_diff_ratio(mem_a, mem_b)
    clean_a = _LINE_HEADER_RE.sub("", mem_a or "").lower()
    clean_b = _LINE_HEADER_RE.sub("", mem_b or "").lower()
    tok_a = [t for t in _WORD_TOK_RE.findall(clean_a) if t not in _DIFF_STOPWORDS]
    tok_b = [t for t in _WORD_TOK_RE.findall(clean_b) if t not in _DIFF_STOPWORDS]
    ca = Counter(tok_a)
    cb = Counter(tok_b)
    only_a = list((ca - cb).elements())
    only_b = list((cb - ca).elements())

    if not only_a and not only_b:
        return False, {"n_substantive_tokens": 0, "seq_diff_ratio": seq_ratio, "has_num_change": False}

    used_b = [False] * len(only_b)
    rem_a: list[str] = []
    for wa in only_a:
        matched = False
        for j, wb in enumerate(only_b):
            if not used_b[j] and _is_micro_word_variant(wa, wb):
                used_b[j] = True
                matched = True
                break
        if not matched:
            rem_a.append(wa)
    rem_b = [wb for j, wb in enumerate(only_b) if not used_b[j]]

    n_sub = len(rem_a) + len(rem_b)
    has_num = any(any(ch.isdigit() for ch in tok) for tok in rem_a + rem_b)
    return (n_sub >= max(1, int(min_substantive_tokens))), {
        "n_substantive_tokens": int(n_sub),
        "seq_diff_ratio": float(seq_ratio),
        "has_num_change": bool(has_num),
    }


class SyncSingleGameALFWorldReplayer:
    """Synchronous single-game TextWorld/ALFWorld adapter for deterministic prefix replay."""

    def __init__(self, gamefile: str, max_steps: int = 30, seed: int = 0):
        import textworld
        import textworld.gym
        try:
            from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
                AlfredDemangler,
                AlfredInfos,
            )
        except ModuleNotFoundError:
            from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        self.gamefile = str(gamefile)
        if not self.gamefile or not Path(self.gamefile).exists():
            raise FileNotFoundError(f"Missing ALFWorld gamefile: {self.gamefile!r}")
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        env_id = textworld.gym.register_games(
            [self.gamefile],
            request_infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=int(max_steps),
            wrappers=wrappers,
        )
        self.environment = textworld.gym.make(env_id)
        self.environment.seed(int(seed))
        self.task = ""

    def reset(self) -> dict[str, Any]:
        observations, infos = self.environment.reset()
        obs0 = str(observations[0])
        self.task = _task_from_observation(obs0)
        return {
            "observation": obs0,
            "task": self.task,
            "admissible_commands": list(infos["admissible_commands"][0]),
            "done": False,
            "won": False,
        }

    def step(self, action: str) -> dict[str, Any]:
        observations, _scores, dones, infos = self.environment.step([str(action)])
        return {
            "observation": str(observations[0]),
            "task": self.task,
            "admissible_commands": list(infos["admissible_commands"][0]),
            "done": bool(dones[0]),
            "won": bool(infos["won"][0]),
        }

    def close(self) -> None:
        if getattr(self, "environment", None) is not None:
            try:
                self.environment.close()
            finally:
                self.environment = None


def build_chat_gen_dataproto(
    obs_texts: list[str],
    tokenizer: Any,
    max_prompt_length: int,
    forced_prefixes: list[str] | None = None,
    do_sample: bool = False,
    pair_ids: list[int] | None = None,
    base_prompt_ids_list: list[list[int] | None] | None = None,
) -> DataProto:
    """Build left-padded `DataProto` prompts (with shared user context budget across paired arms)."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    bsz = len(obs_texts)
    user_ids_list: list[list[int]] = []
    texts_to_encode: list[tuple[int, str]] = []
    for idx, obs_text in enumerate(obs_texts):
        if base_prompt_ids_list is not None and idx < len(base_prompt_ids_list) and base_prompt_ids_list[idx] is not None:
            user_ids_list.append(list(base_prompt_ids_list[idx]))
        else:
            chat_prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": str(obs_text or "")}],
                add_generation_prompt=True,
                tokenize=False,
            )
            user_ids_list.append([])
            texts_to_encode.append((idx, chat_prefix))

    if texts_to_encode:
        enc_u = tokenizer([t for _, t in texts_to_encode], add_special_tokens=False)["input_ids"]
        for (idx, _), ids in zip(texts_to_encode, enc_u):
            user_ids_list[idx] = list(ids)

    forced_ids_list: list[list[int]] = [[] for _ in range(bsz)]
    if forced_prefixes is not None:
        non_empty = [(i, forced_prefixes[i]) for i in range(min(bsz, len(forced_prefixes))) if forced_prefixes[i]]
        if non_empty:
            enc_f = tokenizer([t for _, t in non_empty], add_special_tokens=False)["input_ids"]
            for (idx, _), ids in zip(non_empty, enc_f):
                forced_ids_list[idx] = list(ids)

    # Reserve identical user-context budget across both arms of each pair before appending forced <memory>.
    max_forced_by_idx = [len(f) for f in forced_ids_list]
    if pair_ids is not None and forced_prefixes is not None:
        pair_max_f: dict[int, int] = defaultdict(int)
        for idx, pid in enumerate(pair_ids):
            if max_forced_by_idx[idx] > pair_max_f[pid]:
                pair_max_f[pid] = max_forced_by_idx[idx]
        max_forced_by_idx = [pair_max_f[pair_ids[idx]] for idx in range(bsz)]

    input_ids = torch.full((bsz, max_prompt_length), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_prompt_length), dtype=torch.long)
    raw_prompt_ids: list[list[int]] = []

    for pos in range(bsz):
        u_ids = user_ids_list[pos]
        f_ids = forced_ids_list[pos]
        reserved_f = min(max_forced_by_idx[pos], max(0, max_prompt_length - 1))
        user_budget = max(1, max_prompt_length - reserved_f)
        if len(u_ids) > user_budget:
            u_ids = u_ids[-user_budget:]
        rem_f = max(0, max_prompt_length - len(u_ids))
        ids_list = u_ids + (f_ids[:rem_f] if f_ids else [])
        if len(ids_list) > max_prompt_length:
            ids_list = ids_list[-max_prompt_length:]
        length = len(ids_list)
        if length > 0:
            input_ids[pos, max_prompt_length - length :] = torch.tensor(ids_list, dtype=torch.long)
            attention_mask[pos, max_prompt_length - length :] = 1
        raw_prompt_ids.append(ids_list)

    position_ids = compute_position_id_with_mask(attention_mask)
    return DataProto.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        non_tensors={"raw_prompt_ids": np.array(raw_prompt_ids, dtype=object)},
        meta_info={
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "recompute_log_prob": False,
            "do_sample": bool(do_sample),
        },
    )


def _round_robin_pick(
    candidates: list[dict[str, Any]],
    limit: int,
    rng: random.Random,
    used_trajs: set[str] | None = None,
) -> list[dict[str, Any]]:
    if limit <= 0 or not candidates:
        return []
    by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        if used_trajs is not None and cand["traj_uid"] in used_trajs:
            continue
        by_uid[str(cand["uid"])].append(cand)
    uids = sorted(by_uid.keys())
    rng.shuffle(uids)
    for uid in uids:
        rng.shuffle(by_uid[uid])

    picked: list[dict[str, Any]] = []
    idx_map = {uid: 0 for uid in uids}
    while len(picked) < limit:
        progressed = False
        for uid in uids:
            pos = idx_map[uid]
            if pos < len(by_uid[uid]):
                cand = by_uid[uid][pos]
                idx_map[uid] = pos + 1
                if used_trajs is not None:
                    if cand["traj_uid"] in used_trajs:
                        continue
                    used_trajs.add(cand["traj_uid"])
                picked.append(cand)
                progressed = True
                if len(picked) == limit:
                    break
        if not progressed:
            break
    return picked


def _parse_v3_three_lines(mem: str) -> tuple[list[str], set[str], list[str]]:
    """Parse 3-line structured memory (`Status`, `Entities`, `Checked`/`RuledOut`) domain-agnostically."""
    lines = [ln.strip() for ln in (mem or "").splitlines() if ln.strip()]
    bodies = [ln.split(":", 1)[1].strip().lower() if ":" in ln else ln.lower() for ln in lines]
    while len(bodies) < 3:
        bodies.append("")
    l3_set = {x.strip() for x in bodies[2].split(",") if x.strip() and x.strip() != "none"}
    st_keys = [c.split("=", 1)[0].strip() for c in bodies[0].split(";") if "=" in c]
    return bodies, l3_set, st_keys


def _parse_v3_struct_units(mem: str) -> tuple[list[tuple[str, str]], dict[str, str], dict[str, Any], set[str]]:
    """Parse 3-line memory into generic `(l0_kv_list, l0_kv_map, l1_ent_map, l2_set)` with zero domain keywords."""
    bodies, _, _ = _parse_v3_three_lines(mem)

    l0_list: list[tuple[str, str]] = []
    l0_map: dict[str, str] = {}
    if _norm_text(bodies[0]) not in ("", "none"):
        occ0: Counter[str] = Counter()
        for raw_c in bodies[0].split(";"):
            c = _norm_text(raw_c)
            if not c:
                continue
            if "=" in c:
                k, v = c.split("=", 1)
                kn, vn = _norm_text(k), _norm_text(v)
            else:
                kn, vn = f"_raw:{c}", c
            l0_list.append((kn, vn))
            occ0[kn] += 1
            kid = kn if occ0[kn] == 1 else f"{kn}#{occ0[kn]}"
            l0_map[kid] = vn

    l1_map: dict[str, Any] = {}
    if _norm_text(bodies[1]) not in ("", "none"):
        occ1: Counter[str] = Counter()
        for raw_e in bodies[1].split(";"):
            e = _norm_text(raw_e)
            if not e or e == "none":
                continue
            m_ent = re.match(r"^(.*?)\[(.*)\]\s*$", e)
            if m_ent is not None:
                ek_raw = _norm_text(m_ent.group(1))
                inner = m_ent.group(2)
                attr_pairs: list[tuple[str, str]] = []
                for raw_a in inner.split(","):
                    a = _norm_text(raw_a)
                    if not a:
                        continue
                    if "=" in a:
                        ak, av = a.split("=", 1)
                        attr_pairs.append((_norm_text(ak), _norm_text(av)))
                    else:
                        attr_pairs.append(("_raw", a))
                sig: Any = tuple(sorted(attr_pairs))
            else:
                ek_raw = e
                sig = e
            occ1[ek_raw] += 1
            ek = ek_raw if occ1[ek_raw] == 1 else f"{ek_raw}#{occ1[ek_raw]}"
            l1_map[ek] = sig

    l2_set = {_norm_text(x) for x in bodies[2].split(",") if _norm_text(x) and _norm_text(x) != "none"}
    return l0_list, l0_map, l1_map, l2_set


def analyze_v3_fact_edits(ref_mem: str, cand_mem: str, prev_mem: str = "") -> dict[str, Any]:
    """Count atomic structured slot edits and check static first-clause invariance without domain keywords."""
    r_l0_list, r_l0, r_l1, r_l2 = _parse_v3_struct_units(ref_mem)
    c_l0_list, c_l0, c_l1, c_l2 = _parse_v3_struct_units(cand_mem)
    p_l0_list, _, _, _ = _parse_v3_struct_units(prev_mem) if str(prev_mem or "").strip() else ([], {}, {}, set())

    anchor_first = p_l0_list[0] if p_l0_list else (r_l0_list[0] if r_l0_list else None)
    cand_first = c_l0_list[0] if c_l0_list else None
    goal_drifted = bool(anchor_first is not None and cand_first != anchor_first)

    n_status_edits = sum(1 for k in (set(r_l0.keys()) | set(c_l0.keys())) if r_l0.get(k) != c_l0.get(k))
    n_entity_edits = sum(1 for ek in (set(r_l1.keys()) | set(c_l1.keys())) if r_l1.get(ek) != c_l1.get(ek))
    n_checked_edits = len(r_l2 ^ c_l2)
    n_fact_edits = n_status_edits + n_entity_edits + n_checked_edits
    return {
        "goal_drifted": goal_drifted,
        "n_status_edits": int(n_status_edits),
        "n_entity_edits": int(n_entity_edits),
        "n_checked_edits": int(n_checked_edits),
        "n_primary_edits": int(n_status_edits + n_entity_edits),
        "n_fact_edits": int(n_fact_edits),
    }


def _rank_v3_surgical_candidates(
    main_mem: str,
    obs_context: str,
    valid_cands: list[dict[str, Any]],
    prev_mem: str = "",
) -> dict[str, Any]:
    """Select the most grounded, goal-preserving, single-fact candidate in a 3-line schema without domain keywords."""
    mb, ml3, m_keys = _parse_v3_three_lines(main_mem)
    ctx_toks = (
        set(_WORD_TOK_RE.findall(f"{main_mem} {obs_context}".lower()))
        | {"none", "status", "entities", "checked", "ruledout"}
    )
    norm_counts = Counter(_norm_text(c["alt_mem_text"]) for c in valid_cands)
    best_key: tuple[int, int, int, int, int, int, int, int, int] | None = None
    best_cand = valid_cands[0]
    for c in valid_cands:
        alt_mem = c["alt_mem_text"]
        ab, al3, a_keys = _parse_v3_three_lines(alt_mem)
        ed = analyze_v3_fact_edits(main_mem, alt_mem, prev_mem=prev_mem)
        primary_changed = (ab[0] != mb[0]) or (ab[1] != mb[1])
        ungrounded_toks = len(set(_WORD_TOK_RE.findall(alt_mem.lower())) - ctx_toks)
        dropped_l3 = len(ml3 - al3)
        n_fe = int(ed["n_fact_edits"])
        edit_bucket = 0 if n_fe == 1 else (1 if n_fe == 2 else max(2, n_fe))
        extra_st_keys = max(0, len(a_keys) - len(m_keys))
        lines_changed = sum(1 for x, y in zip(mb[:3], ab[:3]) if x != y)
        freq = norm_counts[_norm_text(alt_mem)]
        key = (
            1 if ed["goal_drifted"] else 0,
            0 if primary_changed else 1,
            ungrounded_toks,
            dropped_l3,
            edit_bucket,
            extra_st_keys,
            lines_changed,
            -freq,
            int(c["k_idx"]),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_cand = c
    return best_cand


def select_cmbc_branch_points(
    batch: DataProto,
    tokenizer: Any,
    max_branches: int = 24,
    min_turn: int = 3,
    max_turn: int = 22,
    max_env_steps: int = 30,
    min_remaining_steps: int = 8,
    stall_quota_frac: float = 0.6,
    verbatim_quota_frac: float | None = None,
    mutated_quota_frac: float | None = None,
    seed: int = 0,
    stats_out: dict[str, float] | None = None,
    memory_schema: str = "v2",
) -> list[dict[str, Any]]:
    """Select stratified `stall_or_revisit` and `post_action_change` branch points from main rollouts."""
    def _write_stats(elig_s: int, elig_m: int, sel_s: int, sel_m: int) -> None:
        if stats_out is not None:
            stats_out["cmbc/n_eligible_stall"] = float(elig_s)
            stats_out["cmbc/n_eligible_mutation"] = float(elig_m)
            stats_out["cmbc/n_selected"] = float(sel_s + sel_m)
            stats_out["cmbc/n_selected_stall"] = float(sel_s)
            stats_out["cmbc/n_selected_mutation"] = float(sel_m)

    bsz = len(batch)
    if bsz == 0 or max_branches <= 0:
        _write_stats(0, 0, 0, 0)
        return []

    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )

    nt = batch.non_tensor_batch
    uid_arr = nt.get("uid")
    traj_uid_arr = nt.get("traj_uid")
    turn_idx_arr = nt.get("turn_idx")
    prev_mem_arr = nt.get("prev_memory")
    anchor_obs_arr = nt.get("anchor_obs")
    gamefile_arr = nt.get("gamefile")
    exec_act_arr = nt.get("executed_action")
    no_eff_arr = nt.get("is_no_effect")
    if (
        uid_arr is None
        or traj_uid_arr is None
        or turn_idx_arr is None
        or prev_mem_arr is None
        or anchor_obs_arr is None
        or gamefile_arr is None
    ):
        _write_stats(0, 0, 0, 0)
        return []

    copy_mask = _get_copy_mask(batch)
    by_traj: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row_idx in range(bsz):
        if copy_mask is not None and bool(copy_mask[row_idx]):
            continue
        t_uid = str(traj_uid_arr[row_idx] or "")
        if not t_uid:
            continue
        by_traj[t_uid].append((int(turn_idx_arr[row_idx]), row_idx))

    stall_cands: list[dict[str, Any]] = []
    mut_cands: list[dict[str, Any]] = []
    is_v3_schema = str(memory_schema or "v2").lower() in ("v3", "v3_1")

    for t_uid, items in by_traj.items():
        items.sort(key=lambda x: x[0])
        turns = [x[0] for x in items]
        traj_rows = [x[1] for x in items]
        # Require contiguous turns 0..L-1 so prefix replay matches exact step indices.
        if turns != list(range(len(traj_rows))):
            continue
        gamefile = str(gamefile_arr[traj_rows[0]] or "").strip()
        if not gamefile:
            continue

        decoded_cache: dict[int, str] = {}
        def _decode_row(r_idx: int) -> str:
            if r_idx not in decoded_cache:
                vlen = int(resp_mask[r_idx].sum().item())
                r_ids = responses[r_idx, :vlen].tolist() if vlen > 0 else []
                decoded_cache[r_idx] = tokenizer.decode(r_ids, skip_special_tokens=True) if r_ids else ""
            return decoded_cache[r_idx]

        seen_obs: set[str] = set()
        first_stall: dict[str, Any] | None = None
        first_mut: dict[str, Any] | None = None
        ep_mut_list: list[dict[str, Any]] = []

        for pos, r_idx in enumerate(traj_rows):
            obs_raw = str(anchor_obs_arr[r_idx] or "")
            obs_norm = _norm_text(obs_raw)
            need_stall = first_stall is None
            need_mut = True if is_v3_schema else (first_mut is None)

            if (
                (need_stall or need_mut)
                and min_turn <= pos <= max_turn
                and (max_env_steps - pos) >= min_remaining_steps
                and str(prev_mem_arr[r_idx] or "").strip()
            ):
                prev_r_idx = traj_rows[pos - 1]
                is_no_eff_prev = (bool(no_eff_arr[prev_r_idx]) if no_eff_arr is not None else False) or (
                    _NO_EFFECT_PHRASE in obs_norm
                )
                is_stall = (obs_norm in seen_obs) or is_no_eff_prev
                is_mut = (not is_stall) and (not is_no_eff_prev) and (not obs_norm.startswith("you arrive at"))

                if (is_stall and need_stall) or (is_mut and need_mut):
                    vlen = int(resp_mask[r_idx].sum().item())
                    r_ids = responses[r_idx, :vlen].tolist() if vlen > 0 else []
                    raw_resp = _decode_row(r_idx)
                    main_mem = extract_mem_text(raw_resp, max_chars=MAX_MEMORY_CHARS)
                    span = (
                        find_memory_token_span(r_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
                        if r_ids
                        else None
                    )
                    schema_ok = (
                        validate_memory_text(main_mem, schema=memory_schema, is_initial_step=False)[0]
                        if (main_mem and is_v3_schema)
                        else bool(main_mem)
                    )
                    if schema_ok and span is not None and span[1] > span[0]:
                        prefix_steps: list[dict[str, str]] = []
                        prefix_valid = True
                        for j in range(pos):
                            pj = traj_rows[j]
                            raw_j = _decode_row(pj)
                            act_j = str(exec_act_arr[pj] or "").strip() if exec_act_arr is not None else ""
                            if not act_j:
                                act_j = _extract_action_fallback(raw_j)
                            if not act_j:
                                prefix_valid = False
                                break
                            next_obs_j = str(anchor_obs_arr[traj_rows[j + 1]] or "")
                            prefix_steps.append(
                                {
                                    "action": act_j,
                                    "observation": next_obs_j,
                                    "raw_response": raw_j,
                                }
                            )
                        if prefix_valid:
                            cand = {
                                "row_idx": int(r_idx),
                                "uid": str(uid_arr[r_idx]),
                                "traj_uid": t_uid,
                                "gamefile": gamefile,
                                "t_start": int(pos),
                                "trigger_pool": "stall_or_revisit" if is_stall else "post_action_change",
                                "main_mem_text": main_mem,
                                "anchor_obs": obs_raw,
                                "prev_mem_text": str(prev_mem_arr[r_idx] or ""),
                                "prefix_steps": prefix_steps,
                            }
                            if is_stall:
                                first_stall = cand
                            elif is_v3_schema:
                                ep_mut_list.append(cand)
                            else:
                                first_mut = cand

            seen_obs.add(obs_norm)

        if is_v3_schema and ep_mut_list:
            mut_pick = (
                ep_mut_list[0]
                if len(ep_mut_list) == 1
                else random.Random(f"{int(seed)}:{t_uid}").choice(ep_mut_list)
            )
            mut_cands.append(mut_pick)
        elif first_mut is not None:
            mut_cands.append(first_mut)
        if first_stall is not None:
            stall_cands.append(first_stall)

    rng = random.Random(int(seed))
    picked: list[dict[str, Any]] = []
    if verbatim_quota_frac is None and mutated_quota_frac is None:
        used_trajs: set[str] = set()
        stall_frac = max(0.0, min(1.0, float(stall_quota_frac)))
        mut_cap = int(round(float(max_branches) * (1.0 - stall_frac)))
        selected = _round_robin_pick(mut_cands, min(max_branches, mut_cap), rng, used_trajs=used_trajs)
        rem = max_branches - len(selected)
        if rem > 0:
            selected.extend(_round_robin_pick(stall_cands, rem, rng, used_trajs=used_trajs))
        rem = max_branches - len(selected)
        if rem > 0:
            selected.extend(_round_robin_pick(mut_cands, rem, rng, used_trajs=used_trajs))

        selected.sort(key=lambda c: c["row_idx"])
        sel_stall = sum(1 for c in selected if c["trigger_pool"] == "stall_or_revisit")
        sel_mut = len(selected) - sel_stall
        _write_stats(len(stall_cands), len(mut_cands), sel_stall, sel_mut)
        return selected

    verb_exact_cands: list[dict[str, Any]] = []
    verb_primary_cands: list[dict[str, Any]] = []
    mutated_cands: list[dict[str, Any]] = []
    random_cands: list[dict[str, Any]] = []
    strat_stall_cands: list[dict[str, Any]] = []

    for t_uid, items in by_traj.items():
        items.sort(key=lambda x: x[0])
        turns = [x[0] for x in items]
        traj_rows = [x[1] for x in items]
        if turns != list(range(len(traj_rows))):
            continue
        gamefile = str(gamefile_arr[traj_rows[0]] or "").strip()
        if not gamefile:
            continue

        decoded_cache: dict[int, str] = {}

        def _decode_row_s(r_idx: int) -> str:
            if r_idx not in decoded_cache:
                vlen = int(resp_mask[r_idx].sum().item())
                r_ids = responses[r_idx, :vlen].tolist() if vlen > 0 else []
                decoded_cache[r_idx] = tokenizer.decode(r_ids, skip_special_tokens=True) if r_ids else ""
            return decoded_cache[r_idx]

        seen_obs: set[str] = set()
        first_stall_s: dict[str, Any] | None = None
        ep_v_exact: list[dict[str, Any]] = []
        ep_v_prim: list[dict[str, Any]] = []
        ep_mut: list[dict[str, Any]] = []
        ep_rand: list[dict[str, Any]] = []

        for pos, r_idx in enumerate(traj_rows):
            obs_raw = str(anchor_obs_arr[r_idx] or "")
            obs_norm = _norm_text(obs_raw)
            prev_mem_s = str(prev_mem_arr[r_idx] or "")
            if (
                min_turn <= pos <= max_turn
                and (max_env_steps - pos) >= min_remaining_steps
                and prev_mem_s.strip()
            ):
                prev_r_idx = traj_rows[pos - 1]
                is_no_eff_prev = (bool(no_eff_arr[prev_r_idx]) if no_eff_arr is not None else False) or (
                    _NO_EFFECT_PHRASE in obs_norm
                )
                is_stall = (obs_norm in seen_obs) or is_no_eff_prev
                is_obs_change = (not is_stall) and (not is_no_eff_prev) and (not obs_norm.startswith("you arrive at"))

                vlen = int(resp_mask[r_idx].sum().item())
                r_ids = responses[r_idx, :vlen].tolist() if vlen > 0 else []
                raw_resp = _decode_row_s(r_idx)
                main_mem = extract_mem_text(raw_resp, max_chars=MAX_MEMORY_CHARS)
                span = (
                    find_memory_token_span(r_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
                    if r_ids
                    else None
                )
                schema_ok = (
                    validate_memory_text(main_mem, schema=memory_schema, is_initial_step=False)[0]
                    if (main_mem and is_v3_schema)
                    else bool(main_mem)
                )
                if schema_ok and span is not None and span[1] > span[0]:
                    prefix_steps: list[dict[str, str]] = []
                    prefix_valid = True
                    for j in range(pos):
                        pj = traj_rows[j]
                        raw_j = _decode_row_s(pj)
                        act_j = str(exec_act_arr[pj] or "").strip() if exec_act_arr is not None else ""
                        if not act_j:
                            act_j = _extract_action_fallback(raw_j)
                        if not act_j:
                            prefix_valid = False
                            break
                        next_obs_j = str(anchor_obs_arr[traj_rows[j + 1]] or "")
                        prefix_steps.append(
                            {
                                "action": act_j,
                                "observation": next_obs_j,
                                "raw_response": raw_j,
                            }
                        )
                    if prefix_valid:
                        base_cand = {
                            "row_idx": int(r_idx),
                            "uid": str(uid_arr[r_idx]),
                            "traj_uid": t_uid,
                            "gamefile": gamefile,
                            "t_start": int(pos),
                            "main_mem_text": main_mem,
                            "anchor_obs": obs_raw,
                            "prev_mem_text": prev_mem_s,
                            "prefix_steps": prefix_steps,
                        }
                        ep_rand.append({**base_cand, "trigger_pool": "random_explore"})
                        if is_stall and first_stall_s is None:
                            first_stall_s = {**base_cand, "trigger_pool": "stall_or_revisit"}
                        elif is_obs_change:
                            if is_v3_schema:
                                exact_verbatim = _norm_text(main_mem) == _norm_text(prev_mem_s)
                                mb, _, _ = _parse_v3_three_lines(main_mem)
                                pb, _, _ = _parse_v3_three_lines(prev_mem_s)
                                primary_verbatim = (mb[0] == pb[0]) and (mb[1] == pb[1])
                            else:
                                exact_verbatim = _norm_text(main_mem) == _norm_text(prev_mem_s)
                                primary_verbatim = exact_verbatim

                            if exact_verbatim:
                                ep_v_exact.append(
                                    {**base_cand, "trigger_pool": "obs_change_mem_verbatim", "verbatim_tier": "all_lines"}
                                )
                            elif primary_verbatim:
                                ep_v_prim.append(
                                    {**base_cand, "trigger_pool": "obs_change_mem_verbatim", "verbatim_tier": "primary_only"}
                                )
                            else:
                                ep_mut.append({**base_cand, "trigger_pool": "state_mutated"})

            seen_obs.add(obs_norm)

        traj_rng = random.Random(f"{int(seed)}:{t_uid}")
        if ep_v_exact:
            verb_exact_cands.append(traj_rng.choice(ep_v_exact))
        if ep_v_prim:
            verb_primary_cands.append(traj_rng.choice(ep_v_prim))
        if ep_mut:
            mutated_cands.append(traj_rng.choice(ep_mut))
        if first_stall_s is not None:
            strat_stall_cands.append(first_stall_s)
        if ep_rand:
            random_cands.append(traj_rng.choice(ep_rand))

    v_frac = max(0.0, float(verbatim_quota_frac or 0.0))
    m_frac = max(0.0, float(mutated_quota_frac or 0.0))
    s_frac = max(0.0, float(stall_quota_frac))
    tot_q = v_frac + m_frac + s_frac
    if tot_q > 1.0:
        v_frac /= tot_q
        m_frac /= tot_q
        s_frac /= tot_q
    r_frac = max(0.0, 1.0 - v_frac - m_frac - s_frac)

    q_verb = int(round(float(max_branches) * v_frac))
    q_mut = int(round(float(max_branches) * m_frac))
    q_stall = int(round(float(max_branches) * s_frac))
    q_rand = max(0, int(max_branches) - q_verb - q_mut - q_stall) if r_frac > 0.0 else 0

    used_trajs_s: set[str] = set()
    selected_s: list[dict[str, Any]] = []

    p_ve = _round_robin_pick(verb_exact_cands, min(q_verb, max_branches - len(selected_s)), rng, used_trajs=used_trajs_s)
    selected_s.extend(p_ve)
    rem_verb = min(q_verb - len(p_ve), max_branches - len(selected_s))
    if rem_verb > 0:
        selected_s.extend(_round_robin_pick(verb_primary_cands, rem_verb, rng, used_trajs=used_trajs_s))

    rem_m = min(q_mut, max_branches - len(selected_s))
    if rem_m > 0:
        selected_s.extend(_round_robin_pick(mutated_cands, rem_m, rng, used_trajs=used_trajs_s))

    rem_s = min(q_stall, max_branches - len(selected_s))
    if rem_s > 0:
        selected_s.extend(_round_robin_pick(strat_stall_cands, rem_s, rng, used_trajs=used_trajs_s))

    rem_r = min(q_rand, max_branches - len(selected_s))
    if rem_r > 0:
        selected_s.extend(_round_robin_pick(random_cands, rem_r, rng, used_trajs=used_trajs_s))

    # Top up any unused quota slots in priority order: verbatim_exact -> mutated -> verbatim_primary -> stall -> random
    for pool in (verb_exact_cands, mutated_cands, verb_primary_cands, strat_stall_cands, random_cands):
        rem_top = max_branches - len(selected_s)
        if rem_top <= 0:
            break
        selected_s.extend(_round_robin_pick(pool, rem_top, rng, used_trajs=used_trajs_s))

    selected_s.sort(key=lambda c: c["row_idx"])
    sel_verb = sum(1 for c in selected_s if c["trigger_pool"] == "obs_change_mem_verbatim")
    sel_verb_exact = sum(
        1 for c in selected_s if c["trigger_pool"] == "obs_change_mem_verbatim" and c.get("verbatim_tier") == "all_lines"
    )
    sel_mut = sum(1 for c in selected_s if c["trigger_pool"] == "state_mutated")
    sel_stall = sum(1 for c in selected_s if c["trigger_pool"] == "stall_or_revisit")
    sel_rand = sum(1 for c in selected_s if c["trigger_pool"] == "random_explore")
    elig_mut_total = len(verb_exact_cands) + len(verb_primary_cands) + len(mutated_cands)
    _write_stats(len(strat_stall_cands), elig_mut_total, sel_stall, sel_verb + sel_mut)
    if stats_out is not None:
        stats_out["cmbc/n_selected"] = float(len(selected_s))
        stats_out["cmbc/n_eligible_verbatim_exact"] = float(len(verb_exact_cands))
        stats_out["cmbc/n_eligible_verbatim_primary"] = float(len(verb_primary_cands))
        stats_out["cmbc/n_eligible_mutated"] = float(len(mutated_cands))
        stats_out["cmbc/n_selected_verbatim"] = float(sel_verb)
        stats_out["cmbc/n_selected_verbatim_exact"] = float(sel_verb_exact)
        stats_out["cmbc/n_selected_mutated"] = float(sel_mut)
        stats_out["cmbc/n_selected_random"] = float(sel_rand)
    return selected_s


def filter_cmbc_alt_memories(
    branch_points: list[dict[str, Any]],
    extra_out: DataProto,
    num_alt: int,
    tokenizer: Any,
    min_mem_diff: float = 0.15,
    diff_filter_mode: str = "substantive",
    stats_out: dict[str, float] | None = None,
    memory_schema: str = "v2",
    forbid_goal_drift: bool = True,
    max_fact_edits: int = 3,
) -> list[dict[str, Any]]:
    """Select an alternative `<memory>` per branch point passing schema + goal-invariance + single-fact filter."""
    extra_prompts = extra_out.batch["prompts"]
    extra_responses = extra_out.batch["responses"]
    extra_attn = extra_out.batch["attention_mask"]
    l_prompt = extra_prompts.size(1)

    mode = str(diff_filter_mode or "substantive").lower()
    is_v3_schema = str(memory_schema or "v2").lower() in ("v3", "v3_1")
    pairs: list[dict[str, Any]] = []
    diffs: list[float] = []
    sub_counts: list[int] = []
    fact_edit_counts: list[int] = []
    rescued_small_edits = 0
    n_rejected_schema = 0
    n_rejected_goal_drift = 0
    n_rejected_multi_fact = 0
    for b_idx, bp in enumerate(branch_points):
        base = b_idx * int(num_alt)
        valid_cands: list[dict[str, Any]] = []
        prev_mem_bp = str(bp.get("prev_mem_text", "") or "")
        for k in range(int(num_alt)):
            ex_idx = base + k
            if ex_idx >= len(extra_out):
                break
            vlen = int(extra_attn[ex_idx, l_prompt:].sum().item())
            if vlen <= 0:
                continue
            r_ids = extra_responses[ex_idx, :vlen].tolist()
            raw_alt = tokenizer.decode(r_ids, skip_special_tokens=True)
            alt_mem = extract_mem_text(raw_alt, max_chars=MAX_MEMORY_CHARS)
            if not alt_mem:
                continue
            span = find_memory_token_span(r_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
            if span is None or span[1] <= span[0]:
                continue
            ok_schema, _ = validate_memory_text(alt_mem, schema=memory_schema, is_initial_step=False)
            if not ok_schema:
                n_rejected_schema += 1
                continue
            if mode == "substantive":
                ok_diff, diff_info = has_substantive_memory_diff(bp["main_mem_text"], alt_mem, min_substantive_tokens=1)
                if not ok_diff:
                    continue
                diff_ratio = float(diff_info["seq_diff_ratio"])
                n_sub = int(diff_info["n_substantive_tokens"])
            else:
                diff_ratio = compute_mem_diff_ratio(bp["main_mem_text"], alt_mem)
                if diff_ratio < float(min_mem_diff):
                    continue
                n_sub = -1
            n_fe = -1
            n_pe = -1
            if is_v3_schema:
                ed_info = analyze_v3_fact_edits(bp["main_mem_text"], alt_mem, prev_mem=prev_mem_bp)
                if bool(forbid_goal_drift) and ed_info["goal_drifted"]:
                    n_rejected_goal_drift += 1
                    continue
                n_fe = int(ed_info["n_fact_edits"])
                n_pe = int(ed_info["n_primary_edits"])
                if int(max_fact_edits) > 0 and n_fe > int(max_fact_edits):
                    n_rejected_multi_fact += 1
                    continue
            cand_rec = {
                **bp,
                "k_idx": int(k),
                "alt_extra_idx": int(ex_idx),
                "alt_mem_text": alt_mem,
                "mem_diff_ratio": float(diff_ratio),
                "n_substantive_diff_tokens": int(n_sub),
                "n_fact_edits": int(n_fe),
                "n_primary_edits": int(n_pe),
            }
            if is_v3_schema and mode == "substantive":
                valid_cands.append(cand_rec)
            else:
                valid_cands = [cand_rec]
                break

        if not valid_cands:
            continue
        if is_v3_schema and mode == "substantive":
            obs_ctx = f"{bp.get('anchor_obs', '')} {prev_mem_bp}"
            chosen = _rank_v3_surgical_candidates(bp["main_mem_text"], obs_ctx, valid_cands, prev_mem=prev_mem_bp)
        else:
            chosen = valid_cands[0]

        chosen_out = {k: v for k, v in chosen.items() if k != "k_idx"}
        pairs.append(chosen_out)
        diffs.append(float(chosen_out["mem_diff_ratio"]))
        if int(chosen_out.get("n_fact_edits", -1)) >= 0:
            fact_edit_counts.append(int(chosen_out["n_fact_edits"]))
        if int(chosen_out["n_substantive_diff_tokens"]) >= 0:
            sub_counts.append(int(chosen_out["n_substantive_diff_tokens"]))
            if float(chosen_out["mem_diff_ratio"]) < float(min_mem_diff):
                rescued_small_edits += 1

    if stats_out is not None:
        stats_out["cmbc/n_passed_diff_filter"] = float(len(pairs))
        stats_out["cmbc/mean_mem_diff_ratio"] = float(sum(diffs) / len(diffs)) if diffs else 0.0
        stats_out["cmbc/n_rescued_small_edits"] = float(rescued_small_edits)
        stats_out["cmbc/n_rejected_invalid_schema"] = float(n_rejected_schema)
        stats_out["cmbc/n_rejected_goal_drift"] = float(n_rejected_goal_drift)
        stats_out["cmbc/n_rejected_multi_fact"] = float(n_rejected_multi_fact)
        if sub_counts:
            stats_out["cmbc/mean_substantive_diff_tokens"] = float(sum(sub_counts) / len(sub_counts))
        if fact_edit_counts:
            stats_out["cmbc/mean_fact_edits"] = float(sum(fact_edit_counts) / len(fact_edit_counts))
    return pairs


def run_cmbc_counterfactual_rollouts(
    pairs: list[dict[str, Any]],
    generate_fn: Callable[[DataProto], DataProto],
    tokenizer: Any,
    max_prompt_length: int,
    max_env_steps: int = 30,
    history_length: int = 2,
    horizon: int = 30,
    gamma: float = 0.95,
    do_sample: bool = False,
    replayer_factory: Callable[[str, int, int], Any] | None = None,
    projection_fn: Callable[[list[str], list[list[str]]], tuple[list[str], list[int]]] | None = None,
    seed: int = 0,
    base_prompts_by_row: dict[int, list[int]] | None = None,
    swap_confirm: bool = False,
    min_return_gap: float = 0.05,
    memory_schema: str = "v2",
    speed_tier_weight: float = 0.0,
    mixed_tier_weight: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Replay prefixes in synchronous single-game envs and roll out M_main vs M_alt continuations."""
    metrics: dict[str, float] = {
        "cmbc/n_replay_ok": 0.0,
        "cmbc/n_replay_failed": 0.0,
        "cmbc/n_win_splits": 0.0,
        "cmbc/n_return_splits": 0.0,
        "cmbc/n_raw_win_splits": 0.0,
        "cmbc/n_raw_return_splits": 0.0,
        "cmbc/n_tier_win_flip": 0.0,
        "cmbc/n_tier_speed_only": 0.0,
        "cmbc/n_tier_mixed_rejected": 0.0,
        "cmbc/n_delayed_diverge_ge1": 0.0,
        "cmbc/n_delayed_diverge_ge_h": 0.0,
        "cmbc/yield_win_flips_per_1k_extra_steps": 0.0,
        "cmbc/main_win_rate": 0.0,
        "cmbc/alt_win_rate": 0.0,
        "cmbc/either_win_rate": 0.0,
        "cmbc/rescued_from_stall_count": 0.0,
        "cmbc/n_swap_tested": 0.0,
        "cmbc/n_swap_confirmed": 0.0,
        "cmbc/swap_confirm_rate": 0.0,
        "cmbc/extra_env_steps": 0.0,
        "cmbc/prefix_replay_steps": 0.0,
    }
    if not pairs:
        return [], metrics

    if replayer_factory is None:
        replayer_factory = lambda gf, ms, sd: SyncSingleGameALFWorldReplayer(gf, max_steps=ms, seed=sd)
    if projection_fn is None:
        _alf_proj = _get_default_alfworld_projection()
        projection_fn = lambda texts, pools: _alf_proj(list(texts), pools, require_memory=False)

    env_pool: dict[tuple[int, int], tuple[Any, Any]] = {}

    def _run_one_pass(
        pass_pairs: list[dict[str, Any]],
        swapped: bool,
        pass_seed: int,
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        lanes: list[dict[str, Any]] = []
        recs: list[dict[str, Any]] = []
        n_fail = 0
        pass_extra_steps = 0
        pass_prefix_steps = 0

        for p_idx, pair in enumerate(pass_pairs):
            t_start = int(pair["t_start"])
            prefix_steps = pair["prefix_steps"]
            if len(prefix_steps) != t_start:
                n_fail += 1
                continue

            pair_key = (int(pair["row_idx"]), int(pair["alt_extra_idx"]))
            reused = pair_key in env_pool
            env_main = None
            env_alt = None
            try:
                if reused:
                    env_main, env_alt = env_pool[pair_key]
                else:
                    env_main = replayer_factory(pair["gamefile"], int(max_env_steps), int(pass_seed) + p_idx)
                    env_alt = replayer_factory(pair["gamefile"], int(max_env_steps), int(pass_seed) + p_idx)
                st_m = env_main.reset()
                st_a = env_alt.reset()

                ep_m = SelfMemoryEpisode(history_length=int(history_length), schema=memory_schema)
                ep_a = SelfMemoryEpisode(history_length=int(history_length), schema=memory_schema)
                ep_m.reset(st_m["observation"], task=st_m.get("task", ""))
                ep_a.reset(st_a["observation"], task=st_a.get("task", ""))

                ok = True
                for ps in prefix_steps:
                    st_m = env_main.step(ps["action"])
                    st_a = env_alt.step(ps["action"])
                    pass_prefix_steps += 2
                    if (
                        st_m["done"]
                        or st_a["done"]
                        or st_m["observation"].strip() != ps["observation"].strip()
                        or st_a["observation"].strip() != ps["observation"].strip()
                    ):
                        ok = False
                        break
                    ep_m.update(ps["action"], st_m["observation"], raw_response=ps["raw_response"])
                    ep_a.update(ps["action"], st_a["observation"], raw_response=ps["raw_response"])

                if not ok:
                    if not reused:
                        if env_main is not None:
                            env_main.close()
                        if env_alt is not None:
                            env_alt.close()
                    n_fail += 1
                    continue
                if not reused:
                    env_pool[pair_key] = (env_main, env_alt)
            except Exception:
                if not reused:
                    if env_main is not None:
                        env_main.close()
                    if env_alt is not None:
                        env_alt.close()
                n_fail += 1
                continue

            rec_idx = len(recs)
            max_turn_limit = min(int(max_env_steps), t_start + int(horizon))
            recs.append(
                {
                    **pair,
                    "won_main": False,
                    "steps_main": t_start,
                    "g_main": 0.0,
                    "won_alt": False,
                    "steps_alt": t_start,
                    "g_alt": 0.0,
                    "raw_won_main": False,
                    "raw_g_main": 0.0,
                    "raw_won_alt": False,
                    "raw_g_alt": 0.0,
                    "credit_valid": True,
                    "reliability_weight": 1.0,
                    "outcome_tier": "pass1_unconfirmed",
                    "first_diverge_offset": -1,
                    "act0_same": False,
                    "acts_main": [],
                    "acts_alt": [],
                }
            )
            row_id = int(pair.get("row_idx", -1))
            shared_base_ids = base_prompts_by_row.get(row_id) if base_prompts_by_row is not None else None
            lane_main = {
                "rec_idx": rec_idx,
                "side": "main",
                "env": env_main,
                "ep": ep_m,
                "state": st_m,
                "mem_text": pair["main_mem_text"],
                "t_start": t_start,
                "cur_step": t_start,
                "max_turn": max_turn_limit,
                "active": True,
                "won": False,
                "base_prompt_ids": shared_base_ids,
                "acts": [],
            }
            lane_alt = {
                "rec_idx": rec_idx,
                "side": "alt",
                "env": env_alt,
                "ep": ep_a,
                "state": st_a,
                "mem_text": pair["alt_mem_text"],
                "t_start": t_start,
                "cur_step": t_start,
                "max_turn": max_turn_limit,
                "active": True,
                "won": False,
                "base_prompt_ids": shared_base_ids,
                "acts": [],
            }
            if swapped:
                lanes.append(lane_alt)
                lanes.append(lane_main)
            else:
                lanes.append(lane_main)
                lanes.append(lane_alt)

        offset = 0
        while offset < int(horizon):
            active = [ln for ln in lanes if ln["active"] and ln["cur_step"] < ln["max_turn"]]
            if not active:
                break

            obs_texts: list[str] = []
            forced_prefixes: list[str] | None = [] if offset == 0 else None
            pair_ids: list[int] | None = [] if offset == 0 else None
            base_ids_batch: list[list[int] | None] | None = [] if offset == 0 else None
            pools: list[list[str]] = []

            for ln in active:
                st = ln["state"]
                ep = ln["ep"]
                ctx = ep.get_recent_context()
                adm_str = format_admissible_actions(st.get("admissible_commands", []))
                prompt_txt = render_self_memory_prompt(
                    task_description=ep.task or st.get("task", ""),
                    step_count=ctx["step_count"],
                    history_length=ctx["history_length"],
                    action_history=ctx["action_history"],
                    current_observation=st["observation"],
                    admissible_actions=adm_str,
                    previous_memory=ep.render(),
                    schema=memory_schema,
                )
                obs_texts.append(prompt_txt)
                pools.append(list(st.get("admissible_commands", [])))
                if forced_prefixes is not None:
                    forced_prefixes.append(f"<memory>\n{ln['mem_text']}\n</memory>\n")
                    pair_ids.append(int(ln["rec_idx"]))
                    base_ids_batch.append(ln["base_prompt_ids"])

            gen_dp = build_chat_gen_dataproto(
                obs_texts=obs_texts,
                tokenizer=tokenizer,
                max_prompt_length=max_prompt_length,
                forced_prefixes=forced_prefixes,
                do_sample=do_sample,
                pair_ids=pair_ids,
                base_prompt_ids_list=base_ids_batch,
            )
            gen_out = generate_fn(gen_dp)
            gen_resps = gen_out.batch["responses"]
            gen_l_prompt = gen_out.batch["prompts"].size(1)
            gen_attn = gen_out.batch["attention_mask"]

            raw_texts: list[str] = []
            for idx in range(len(active)):
                vlen = int(gen_attn[idx, gen_l_prompt:].sum().item())
                r_ids = gen_resps[idx, :vlen].tolist() if vlen > 0 else []
                comp = tokenizer.decode(r_ids, skip_special_tokens=True) if r_ids else ""
                if forced_prefixes is not None:
                    raw_texts.append(f"{forced_prefixes[idx]}{comp}")
                else:
                    raw_texts.append(comp)

            acts, _valids = projection_fn(list(raw_texts), pools)

            for ln, act, raw_resp in zip(active, acts, raw_texts):
                act_clean = str(act or "").strip()
                ln["acts"].append(act_clean)
                nxt = ln["env"].step(act_clean)
                pass_extra_steps += 1
                ln["cur_step"] += 1
                if offset == 0:
                    ln["ep"].update(act_clean, nxt["observation"], raw_response=raw_resp, memory_text=ln["mem_text"])
                else:
                    ln["ep"].update(act_clean, nxt["observation"], raw_response=raw_resp)
                ln["state"] = nxt
                if nxt.get("won", False) or nxt.get("done", False):
                    ln["won"] = bool(nxt.get("won", False))
                    ln["active"] = False
                elif ln["cur_step"] >= ln["max_turn"]:
                    ln["active"] = False

            offset += 1

        for ln in lanes:
            rec = recs[ln["rec_idx"]]
            won = bool(ln["won"])
            steps = int(ln["cur_step"])
            t_start = int(rec["t_start"])
            ret = float(won) * (float(gamma) ** max(0, steps - 1 - t_start))
            if ln["side"] == "main":
                rec["won_main"] = won
                rec["raw_won_main"] = won
                rec["p1_won_main"] = won
                rec["steps_main"] = steps
                rec["g_main"] = float(ret)
                rec["raw_g_main"] = float(ret)
                rec["p1_g_main"] = float(ret)
                rec["acts_main"] = list(ln["acts"])
            else:
                rec["won_alt"] = won
                rec["raw_won_alt"] = won
                rec["p1_won_alt"] = won
                rec["steps_alt"] = steps
                rec["g_alt"] = float(ret)
                rec["raw_g_alt"] = float(ret)
                rec["p1_g_alt"] = float(ret)
                rec["acts_alt"] = list(ln["acts"])

        for rec in recs:
            am, aa = rec["acts_main"], rec["acts_alt"]
            common = min(len(am), len(aa))
            div_off = -1
            for off_i in range(common):
                if _norm_text(am[off_i]) != _norm_text(aa[off_i]):
                    div_off = off_i
                    break
            if div_off == -1 and len(am) != len(aa):
                div_off = common
            rec["first_diverge_offset"] = int(div_off)
            rec["act0_same"] = bool(common > 0 and _norm_text(am[0]) == _norm_text(aa[0]))
        return recs, n_fail, pass_extra_steps, pass_prefix_steps

    total_extra_steps = 0
    total_prefix_steps = 0
    n_tier_win_flip = 0
    n_tier_speed_only = 0
    n_tier_mixed_rejected = 0
    try:
        pair_records, n_replay_failed, p1_extra, p1_prefix = _run_one_pass(pairs, swapped=False, pass_seed=int(seed))
        total_extra_steps += p1_extra
        total_prefix_steps += p1_prefix

        if swap_confirm and pair_records:
            split_indices = [
                i for i, r in enumerate(pair_records) if abs(float(r["g_alt"]) - float(r["g_main"])) >= float(min_return_gap)
            ]
            for i, r in enumerate(pair_records):
                if abs(float(r["g_alt"]) - float(r["g_main"])) < float(min_return_gap):
                    r["outcome_tier"] = "below_gap"
            metrics["cmbc/n_swap_tested"] = float(len(split_indices))
            if split_indices:
                swap_inputs = [pair_records[i] for i in split_indices]
                swap_recs, _swap_fail, p2_extra, p2_prefix = _run_one_pass(
                    swap_inputs, swapped=True, pass_seed=int(seed) + 100003
                )
                total_extra_steps += p2_extra
                total_prefix_steps += p2_prefix
                swap_map = {(int(r["row_idx"]), int(r["alt_extra_idx"])): r for r in swap_recs}
                n_conf = 0
                for idx in split_indices:
                    r1 = pair_records[idx]
                    key = (int(r1["row_idx"]), int(r1["alt_extra_idx"]))
                    r2 = swap_map.get(key)
                    d1 = float(r1["raw_g_alt"]) - float(r1["raw_g_main"])
                    d2 = (float(r2["raw_g_alt"]) - float(r2["raw_g_main"])) if r2 is not None else 0.0
                    w1_m, w1_a = bool(r1["raw_won_main"]), bool(r1["raw_won_alt"])
                    if r2 is not None:
                        w2_m, w2_a = bool(r2["raw_won_main"]), bool(r2["raw_won_alt"])
                        r1["p2_won_main"] = w2_m
                        r1["p2_won_alt"] = w2_a
                        r1["p2_g_main"] = float(r2["raw_g_main"])
                        r1["p2_g_alt"] = float(r2["raw_g_alt"])
                        r1["p2_first_diverge_offset"] = int(r2["first_diverge_offset"])
                    else:
                        w2_m, w2_a = False, False

                    if r2 is not None and (w1_m != w1_a) and (w2_m != w2_a) and (w1_a == w2_a) and (d1 * d2 > 0.0):
                        r1["outcome_tier"] = "consistent_win_flip"
                        r1["swap_confirmed"] = True
                        r1["reliability_weight"] = 1.0
                        r1["credit_valid"] = True
                        r1["g_main"] = 0.5 * (float(r1["raw_g_main"]) + float(r2["raw_g_main"]))
                        r1["g_alt"] = 0.5 * (float(r1["raw_g_alt"]) + float(r2["raw_g_alt"]))
                        n_tier_win_flip += 1
                        n_conf += 1
                    elif (
                        r2 is not None
                        and w1_m
                        and w1_a
                        and w2_m
                        and w2_a
                        and (d1 * d2 > 0.0)
                        and abs(d2) >= float(min_return_gap)
                    ):
                        r1["outcome_tier"] = "consistent_speed_only"
                        r1["swap_confirmed"] = True
                        r1["reliability_weight"] = float(speed_tier_weight)
                        r1["credit_valid"] = float(speed_tier_weight) > 0.0
                        r1["g_main"] = 0.5 * (float(r1["raw_g_main"]) + float(r2["raw_g_main"]))
                        r1["g_alt"] = 0.5 * (float(r1["raw_g_alt"]) + float(r2["raw_g_alt"]))
                        n_tier_speed_only += 1
                        if r1["credit_valid"]:
                            n_conf += 1
                    elif r2 is not None and (d1 * d2 > 0.0) and abs(d2) >= float(min_return_gap):
                        r1["outcome_tier"] = "mixed_win_and_speed"
                        r1["swap_confirmed"] = float(mixed_tier_weight) > 0.0
                        r1["reliability_weight"] = float(mixed_tier_weight)
                        r1["credit_valid"] = float(mixed_tier_weight) > 0.0
                        if r1["credit_valid"]:
                            r1["g_main"] = 0.5 * (float(r1["raw_g_main"]) + float(r2["raw_g_main"]))
                            r1["g_alt"] = 0.5 * (float(r1["raw_g_alt"]) + float(r2["raw_g_alt"]))
                            n_conf += 1
                        else:
                            n_tier_mixed_rejected += 1
                    else:
                        r1["outcome_tier"] = "disagreed_or_noise"
                        r1["swap_confirmed"] = False
                        r1["reliability_weight"] = 0.0
                        r1["credit_valid"] = False
                metrics["cmbc/n_swap_confirmed"] = float(n_conf)
                metrics["cmbc/swap_confirm_rate"] = float(n_conf / max(1, len(split_indices)))
        else:
            for r1 in pair_records:
                if abs(float(r1["g_alt"]) - float(r1["g_main"])) >= float(min_return_gap):
                    if r1["won_main"] != r1["won_alt"]:
                        r1["outcome_tier"] = "unconfirmed_win_flip"
                        n_tier_win_flip += 1
                    elif r1["won_main"] and r1["won_alt"]:
                        r1["outcome_tier"] = "unconfirmed_speed_only"
                        n_tier_speed_only += 1
    finally:
        for env_main, env_alt in env_pool.values():
            if env_main is not None:
                env_main.close()
            if env_alt is not None:
                env_alt.close()

    n_ok = len(pair_records)
    metrics["cmbc/n_replay_ok"] = float(n_ok)
    metrics["cmbc/n_replay_failed"] = float(n_replay_failed)
    metrics["cmbc/extra_env_steps"] = float(total_extra_steps)
    metrics["cmbc/prefix_replay_steps"] = float(total_prefix_steps)
    metrics["cmbc/n_tier_win_flip"] = float(n_tier_win_flip)
    metrics["cmbc/n_tier_speed_only"] = float(n_tier_speed_only)
    metrics["cmbc/n_tier_mixed_rejected"] = float(n_tier_mixed_rejected)
    metrics["cmbc/yield_win_flips_per_1k_extra_steps"] = (
        float(1000.0 * n_tier_win_flip / total_extra_steps) if total_extra_steps > 0 else 0.0
    )
    if n_ok > 0:
        raw_win_splits = sum(1 for r in pair_records if r["won_main"] != r["won_alt"])
        raw_ret_splits = sum(1 for r in pair_records if abs(float(r["g_main"]) - float(r["g_alt"])) > 1e-6)
        valid_splits = [
            r
            for r in pair_records
            if r.get("credit_valid", True) and abs(float(r["g_main"]) - float(r["g_alt"])) >= float(min_return_gap)
        ]
        win_splits = sum(1 for r in valid_splits if r["won_main"] != r["won_alt"])
        ret_splits = sum(
            1
            for r in pair_records
            if r.get("credit_valid", True) and abs(float(r["g_main"]) - float(r["g_alt"])) > 1e-6
        )
        delayed_ge1 = sum(1 for r in valid_splits if int(r.get("first_diverge_offset", -1)) >= 1)
        delayed_geh = sum(1 for r in valid_splits if int(r.get("first_diverge_offset", -1)) >= int(history_length))
        m_wins = sum(1 for r in pair_records if r["won_main"])
        a_wins = sum(1 for r in pair_records if r["won_alt"])
        either_wins = sum(1 for r in pair_records if r["won_main"] or r["won_alt"])
        rescued = sum(
            1
            for r in valid_splits
            if r["trigger_pool"] == "stall_or_revisit"
            and (not r["won_main"])
            and r["won_alt"]
        )
        metrics["cmbc/n_raw_win_splits"] = float(raw_win_splits)
        metrics["cmbc/n_raw_return_splits"] = float(raw_ret_splits)
        metrics["cmbc/n_win_splits"] = float(win_splits)
        metrics["cmbc/n_return_splits"] = float(ret_splits)
        metrics["cmbc/n_delayed_diverge_ge1"] = float(delayed_ge1)
        metrics["cmbc/n_delayed_diverge_ge_h"] = float(delayed_geh)
        metrics["cmbc/main_win_rate"] = float(m_wins / n_ok)
        metrics["cmbc/alt_win_rate"] = float(a_wins / n_ok)
        metrics["cmbc/either_win_rate"] = float(either_wins / n_ok)
        metrics["cmbc/rescued_from_stall_count"] = float(rescued)

    return pair_records, metrics


def _prefix_char_offsets(mem_ids: list[int], tokenizer: Any) -> tuple[str, list[int]]:
    """Decode `mem_ids` and compute monotonic cumulative character offsets `[0..len(full_text)]`."""
    prefix_lens = [0]
    full_text = ""
    for k in range(1, len(mem_ids) + 1):
        full_text = tokenizer.decode(mem_ids[:k], skip_special_tokens=False)
        prefix_lens.append(len(full_text))
    return full_text, prefix_lens


def _char_spans_to_tok_mask(n_tok: int, prefix_lens: list[int], spans: list[tuple[int, int]]) -> list[bool]:
    mask = [False] * n_tok
    for cs, ce in spans:
        if ce <= cs:
            continue
        for t in range(n_tok):
            if prefix_lens[t] < ce and prefix_lens[t + 1] > cs:
                mask[t] = True
    return mask


def _split_delim_char_spans(text: str, base_offset: int, delim: str) -> list[dict[str, Any]]:
    """Split `text` by `delim`, recording exact trimmed char span and left/right removal spans."""
    raw_segs: list[tuple[int, int, int, int]] = []
    pos = 0
    n = len(text)
    d_len = len(delim)
    while pos <= n:
        idx = text.find(delim, pos)
        seg_e = idx if idx != -1 else n
        raw_segs.append((pos, seg_e, idx if idx != -1 else seg_e, (idx + d_len) if idx != -1 else seg_e))
        if idx == -1:
            break
        pos = idx + d_len

    items: list[dict[str, Any]] = []
    for seg_idx, (rs, re_pos, delim_s, delim_e) in enumerate(raw_segs):
        seg_str = text[rs:re_pos]
        if not seg_str.strip():
            continue
        ls_rel = rs + (len(seg_str) - len(seg_str.lstrip()))
        le_rel = re_pos - (len(seg_str) - len(seg_str.rstrip()))
        items.append(
            {
                "s": base_offset + ls_rel,
                "e": base_offset + le_rel,
                "text": text[ls_rel:le_rel],
                "left_delim_s": base_offset + (raw_segs[seg_idx - 1][2] if seg_idx > 0 else ls_rel),
                "right_delim_e": base_offset + delim_e,
                "has_right_delim": delim_e > delim_s,
            }
        )

    out: list[dict[str, Any]] = []
    m = len(items)
    for i, it in enumerate(items):
        if i > 0:
            rem_s, rem_e = it["left_delim_s"], it["e"]
        elif m > 1:
            nxt_s = items[i + 1]["s"]
            rem_s, rem_e = it["s"], nxt_s
        else:
            rem_s, rem_e = it["s"], it["e"]
        out.append({"s": it["s"], "e": it["e"], "rem_s": rem_s, "rem_e": rem_e, "text": it["text"]})
    return out


def _parse_structured_mem_spans(full_text: str) -> dict[str, Any] | None:
    """Parse `<memory>...</memory>` text into 3 `Header: body` lines with exact character offsets."""
    m_open = re.search(r"<memory>", full_text, re.IGNORECASE)
    inner_s = m_open.end() if m_open else 0
    m_close = re.search(r"</memory>", full_text[inner_s:], re.IGNORECASE)
    inner_e = (inner_s + m_close.start()) if m_close else len(full_text)
    close_s = (inner_s + m_close.start()) if m_close else inner_e
    close_e = (inner_s + m_close.end()) if m_close else inner_e

    lines: list[dict[str, Any]] = []
    pos = inner_s
    while pos < inner_e:
        nl_pos = full_text.find("\n", pos, inner_e)
        raw_end = nl_pos if nl_pos != -1 else inner_e
        next_pos = (nl_pos + 1) if nl_pos != -1 else inner_e
        raw_line = full_text[pos:raw_end]
        if raw_line.strip():
            ls = pos + (len(raw_line) - len(raw_line.lstrip()))
            le = raw_end - (len(raw_line) - len(raw_line.rstrip()))
            colon_rel = raw_line.find(":")
            if colon_rel == -1:
                return None
            bs = pos + colon_rel + 1
            while bs < le and full_text[bs].isspace():
                bs += 1
            header = full_text[ls : pos + colon_rel].strip().lower()
            has_nl = nl_pos != -1
            line_end_with_nl = next_pos if has_nl else le
            lines.append(
                {
                    "header": header,
                    "line_s": ls,
                    "line_e": le,
                    "line_end_with_nl": line_end_with_nl,
                    "has_nl": has_nl,
                    "body_s": bs,
                    "body_e": le,
                    "body": full_text[bs:le],
                }
            )
        pos = next_pos

    if len(lines) != 3:
        return None
    return {"lines": lines, "close_s": close_s, "close_e": close_e}


def compute_structured_memory_credit_masks(
    win_mem_ids: list[int],
    lose_mem_ids: list[int],
    tokenizer: Any,
) -> dict[str, Any]:
    """Field-aligned structured credit mask + edit-boundary anchors for 3-line `<memory>` pairs."""
    win_text, win_pref = _prefix_char_offsets(win_mem_ids, tokenizer)
    lose_text, lose_pref = _prefix_char_offsets(lose_mem_ids, tokenizer)
    n_w = len(win_mem_ids)
    n_l = len(lose_mem_ids)

    w_parsed = _parse_structured_mem_spans(win_text)
    l_parsed = _parse_structured_mem_spans(lose_text)

    if w_parsed is None or l_parsed is None:
        w_mask = compute_token_diff_mask(win_mem_ids, lose_mem_ids)
        l_mask = compute_token_diff_mask(lose_mem_ids, win_mem_ids)
        w_bound = False
        l_bound = False
        if w_mask and not any(w_mask):
            w_mask[-1] = True
            w_bound = True
        if l_mask and not any(l_mask):
            l_mask[-1] = True
            l_bound = True
        return {
            "win_mask": w_mask,
            "lose_mask": l_mask,
            "win_body_tok_groups": [list(range(n_w))],
            "lose_body_tok_groups": [list(range(n_l))],
            "win_line_tok_groups": [list(range(n_w))],
            "lose_line_tok_groups": [list(range(n_l))],
            "changed_lines": [0],
            "win_has_boundary": w_bound,
            "lose_has_boundary": l_bound,
            "used_fallback": True,
        }

    w_lines = w_parsed["lines"]
    l_lines = l_parsed["lines"]

    w_line_spans: list[list[tuple[int, int]]] = [[], [], []]
    l_line_spans: list[list[tuple[int, int]]] = [[], [], []]
    w_bound_lines = [False, False, False]
    l_bound_lines = [False, False, False]
    changed_lines_set: set[int] = set()

    # Line 0: semicolon-separated generic `key=val` clauses
    def _parse_kv_line(line_info: dict[str, Any], full_text: str) -> tuple[dict[str, dict[str, Any]], tuple[int, int] | None]:
        body = line_info["body"]
        bs = line_info["body_s"]
        be = line_info["body_e"]
        if _norm_text(body) == "none":
            return {}, (bs, be)
        out: dict[str, dict[str, Any]] = {}
        occ: Counter[str] = Counter()
        for it in _split_delim_char_spans(body, bs, ";"):
            txt = it["text"]
            eq = txt.find("=")
            if eq != -1:
                k_raw = _norm_text(txt[:eq])
                vs = it["s"] + eq + 1
                while vs < it["e"] and full_text[vs].isspace():
                    vs += 1
                val_norm = _norm_text(full_text[vs : it["e"]])
                occ[k_raw] += 1
                k_id = k_raw if occ[k_raw] == 1 else f"{k_raw}#{occ[k_raw]}"
                out[k_id] = {**it, "val_s": vs, "val_e": it["e"], "val_norm": val_norm}
            else:
                k_raw = f"_raw:{_norm_text(txt)}"
                occ[k_raw] += 1
                k_id = k_raw if occ[k_raw] == 1 else f"{k_raw}#{occ[k_raw]}"
                out[k_id] = {**it, "val_s": it["s"], "val_e": it["e"], "val_norm": _norm_text(txt)}
        return out, None

    w_kv, w_kv_none = _parse_kv_line(w_lines[0], win_text)
    l_kv, l_kv_none = _parse_kv_line(l_lines[0], lose_text)
    for k in set(w_kv.keys()) | set(l_kv.keys()):
        if k in w_kv and k in l_kv:
            if w_kv[k]["val_norm"] != l_kv[k]["val_norm"]:
                w_line_spans[0].append((w_kv[k]["val_s"], w_kv[k]["val_e"]))
                l_line_spans[0].append((l_kv[k]["val_s"], l_kv[k]["val_e"]))
                changed_lines_set.add(0)
        elif k in w_kv:
            w_line_spans[0].append((w_kv[k]["rem_s"], w_kv[k]["rem_e"]))
            l_bound_lines[0] = True
            changed_lines_set.add(0)
        else:
            l_line_spans[0].append((l_kv[k]["rem_s"], l_kv[k]["rem_e"]))
            w_bound_lines[0] = True
            changed_lines_set.add(0)

    # Line 1: semicolon-separated generic `entity_key [attr=val, ...]` items
    def _parse_entities_line(line_info: dict[str, Any], full_text: str) -> tuple[dict[str, dict[str, Any]], tuple[int, int] | None]:
        body = line_info["body"]
        bs = line_info["body_s"]
        be = line_info["body_e"]
        if _norm_text(body) == "none":
            return {}, (bs, be)
        out: dict[str, dict[str, Any]] = {}
        occ: Counter[str] = Counter()
        for it in _split_delim_char_spans(body, bs, ";"):
            txt = it["text"]
            m_ent = re.match(r"^(.*?)\[(.*)\]\s*$", txt)
            if m_ent is not None:
                ekey_raw = _norm_text(m_ent.group(1))
                lb_pos = it["s"] + txt.find("[", len(m_ent.group(1)))
                rb_pos = it["s"] + m_ent.end(2)
                inner_attr = full_text[lb_pos + 1 : rb_pos]
                attrs: dict[str, dict[str, Any]] = {}
                a_occ: Counter[str] = Counter()
                attrs_ok = True
                for ait in _split_delim_char_spans(inner_attr, lb_pos + 1, ","):
                    atxt = ait["text"]
                    eq = atxt.find("=")
                    if eq == -1:
                        attrs_ok = False
                        break
                    ak = _norm_text(atxt[:eq])
                    avs = ait["s"] + eq + 1
                    while avs < ait["e"] and full_text[avs].isspace():
                        avs += 1
                    a_occ[ak] += 1
                    ak_id = ak if a_occ[ak] == 1 else f"{ak}#{a_occ[ak]}"
                    attrs[ak_id] = {**ait, "val_s": avs, "val_e": ait["e"], "val_norm": _norm_text(full_text[avs : ait["e"]])}
                occ[ekey_raw] += 1
                ekey = ekey_raw if occ[ekey_raw] == 1 else f"{ekey_raw}#{occ[ekey_raw]}"
                out[ekey] = {**it, "attrs": attrs if attrs_ok else None, "rb_pos": rb_pos, "norm": _norm_text(txt)}
            else:
                ekey_raw = _norm_text(txt)
                occ[ekey_raw] += 1
                ekey = ekey_raw if occ[ekey_raw] == 1 else f"{ekey_raw}#{occ[ekey_raw]}"
                out[ekey] = {**it, "attrs": None, "rb_pos": -1, "norm": ekey_raw}
        return out, None

    w_ents, w_ent_none = _parse_entities_line(w_lines[1], win_text)
    l_ents, l_ent_none = _parse_entities_line(l_lines[1], lose_text)
    for ek in set(w_ents.keys()) | set(l_ents.keys()):
        if ek in w_ents and ek in l_ents:
            we_it, le_it = w_ents[ek], l_ents[ek]
            if we_it["attrs"] is not None and le_it["attrs"] is not None:
                wa, la = we_it["attrs"], le_it["attrs"]
                for ak in set(wa.keys()) | set(la.keys()):
                    if ak in wa and ak in la:
                        if wa[ak]["val_norm"] != la[ak]["val_norm"]:
                            w_line_spans[1].append((wa[ak]["val_s"], wa[ak]["val_e"]))
                            l_line_spans[1].append((la[ak]["val_s"], la[ak]["val_e"]))
                            changed_lines_set.add(1)
                    elif ak in wa:
                        w_line_spans[1].append((wa[ak]["rem_s"], wa[ak]["rem_e"]))
                        if le_it["rb_pos"] >= 0:
                            l_line_spans[1].append((le_it["rb_pos"], le_it["rb_pos"] + 1))
                        else:
                            l_bound_lines[1] = True
                        changed_lines_set.add(1)
                    else:
                        l_line_spans[1].append((la[ak]["rem_s"], la[ak]["rem_e"]))
                        if we_it["rb_pos"] >= 0:
                            w_line_spans[1].append((we_it["rb_pos"], we_it["rb_pos"] + 1))
                        else:
                            w_bound_lines[1] = True
                        changed_lines_set.add(1)
            elif we_it["norm"] != le_it["norm"]:
                w_line_spans[1].append((we_it["s"], we_it["e"]))
                l_line_spans[1].append((le_it["s"], le_it["e"]))
                changed_lines_set.add(1)
        elif ek in w_ents:
            w_line_spans[1].append((w_ents[ek]["rem_s"], w_ents[ek]["rem_e"]))
            l_bound_lines[1] = True
            changed_lines_set.add(1)
        else:
            l_line_spans[1].append((l_ents[ek]["rem_s"], l_ents[ek]["rem_e"]))
            w_bound_lines[1] = True
            changed_lines_set.add(1)

    # Line 2: comma-separated generic set items
    def _parse_set_line(line_info: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], tuple[int, int] | None]:
        body = line_info["body"]
        bs = line_info["body_s"]
        be = line_info["body_e"]
        if _norm_text(body) == "none":
            return {}, (bs, be)
        out: dict[str, dict[str, Any]] = {}
        occ: Counter[str] = Counter()
        for it in _split_delim_char_spans(body, bs, ","):
            kn = _norm_text(it["text"])
            if not kn or kn == "none":
                continue
            occ[kn] += 1
            k_id = kn if occ[kn] == 1 else f"{kn}#{occ[kn]}"
            out[k_id] = it
        return out, None

    w_set, w_set_none = _parse_set_line(w_lines[2])
    l_set, l_set_none = _parse_set_line(l_lines[2])
    for ik in set(w_set.keys()) | set(l_set.keys()):
        if ik in w_set and ik not in l_set:
            w_line_spans[2].append((w_set[ik]["rem_s"], w_set[ik]["rem_e"]))
            l_bound_lines[2] = True
            changed_lines_set.add(2)
        elif ik in l_set and ik not in w_set:
            l_line_spans[2].append((l_set[ik]["rem_s"], l_set[ik]["rem_e"]))
            w_bound_lines[2] = True
            changed_lines_set.add(2)

    w_none_spans = [w_kv_none, w_ent_none, w_set_none]
    l_none_spans = [l_kv_none, l_ent_none, l_set_none]

    def _resolve_line_masks(
        n_tok: int,
        pref: list[int],
        lines_info: list[dict[str, Any]],
        none_spans: list[tuple[int, int] | None],
        line_spans: list[list[tuple[int, int]]],
        bound_flags: list[bool],
        close_s: int,
        close_e: int,
    ) -> tuple[list[bool], bool]:
        full_mask = [False] * n_tok
        used_boundary = False
        for l_idx in range(3):
            l_mask = _char_spans_to_tok_mask(n_tok, pref, line_spans[l_idx])
            if bound_flags[l_idx] and not any(l_mask):
                b_spans: list[tuple[int, int]] = []
                if none_spans[l_idx] is not None:
                    b_spans.append(none_spans[l_idx])  # type: ignore[arg-type]
                li = lines_info[l_idx]
                if li["has_nl"] and li["line_end_with_nl"] > li["line_e"]:
                    b_spans.append((li["line_e"], li["line_end_with_nl"]))
                elif l_idx == 2 and close_e > close_s:
                    b_spans.append((close_s, close_e))
                else:
                    b_spans.append((li["body_s"], li["body_e"]))
                b_mask = _char_spans_to_tok_mask(n_tok, pref, b_spans)
                if not any(b_mask) and n_tok > 0:
                    lt = [
                        t
                        for t in range(n_tok)
                        if pref[t] < li["line_end_with_nl"] and pref[t + 1] > li["line_s"]
                    ]
                    if lt:
                        b_mask[lt[-1]] = True
                # Expand local stopping boundary up to 3 tokens using trailing retained body tokens of the SAME line
                # so pure-deletion pairs have sufficient local capacity without cross-field spillover.
                n_b = sum(1 for x in b_mask if x)
                if 0 < n_b < 3 and none_spans[l_idx] is None:
                    tail_body = [
                        t
                        for t in range(n_tok)
                        if pref[t] < li["line_e"] and pref[t + 1] > li["body_s"] and (not b_mask[t])
                    ]
                    for ti in tail_body[-(3 - n_b) :]:
                        b_mask[ti] = True
                if any(b_mask):
                    used_boundary = True
                l_mask = [a or b for a, b in zip(l_mask, b_mask)]
            full_mask = [a or b for a, b in zip(full_mask, l_mask)]
        return full_mask, used_boundary

    w_mask, w_bound_used = _resolve_line_masks(
        n_w, win_pref, w_lines, w_none_spans, w_line_spans, w_bound_lines, w_parsed["close_s"], w_parsed["close_e"]
    )
    l_mask, l_bound_used = _resolve_line_masks(
        n_l, lose_pref, l_lines, l_none_spans, l_line_spans, l_bound_lines, l_parsed["close_s"], l_parsed["close_e"]
    )

    if (not any(w_mask)) and (not any(l_mask)):
        w_mask = compute_token_diff_mask(win_mem_ids, lose_mem_ids)
        l_mask = compute_token_diff_mask(lose_mem_ids, win_mem_ids)
        changed_lines_set = {0, 1, 2}
    elif not any(w_mask) and w_lines:
        li = w_lines[max(changed_lines_set) if changed_lines_set else 0]
        w_mask = _char_spans_to_tok_mask(
            n_w, win_pref, [(li["line_e"], li["line_end_with_nl"]) if li["has_nl"] else (li["body_s"], li["body_e"])]
        )
        w_bound_used = w_bound_used or any(w_mask)
    elif not any(l_mask) and l_lines:
        li = l_lines[max(changed_lines_set) if changed_lines_set else 0]
        l_mask = _char_spans_to_tok_mask(
            n_l, lose_pref, [(li["line_e"], li["line_end_with_nl"]) if li["has_nl"] else (li["body_s"], li["body_e"])]
        )
        l_bound_used = l_bound_used or any(l_mask)

    def _build_tok_groups(n_tok: int, pref: list[int], lines_info: list[dict[str, Any]]) -> tuple[list[list[int]], list[list[int]]]:
        body_groups: list[list[int]] = []
        line_groups: list[list[int]] = []
        for li in lines_info:
            b_toks = [t for t in range(n_tok) if pref[t] < li["line_end_with_nl"] and pref[t + 1] > li["body_s"]]
            l_toks = [t for t in range(n_tok) if pref[t] < li["line_end_with_nl"] and pref[t + 1] > li["line_s"]]
            body_groups.append(b_toks)
            line_groups.append(l_toks)
        return body_groups, line_groups

    w_body_toks, w_line_toks = _build_tok_groups(n_w, win_pref, w_lines)
    l_body_toks, l_line_toks = _build_tok_groups(n_l, lose_pref, l_lines)

    return {
        "win_mask": w_mask,
        "lose_mask": l_mask,
        "win_body_tok_groups": w_body_toks,
        "lose_body_tok_groups": l_body_toks,
        "win_line_tok_groups": w_line_toks,
        "lose_line_tok_groups": l_line_toks,
        "changed_lines": sorted(changed_lines_set) if changed_lines_set else [0],
        "win_has_boundary": bool(w_bound_used),
        "lose_has_boundary": bool(l_bound_used),
        "used_fallback": False,
    }


def _allocate_budget_weights(
    mask: list[bool],
    budget: float,
    max_token_adv: float = 6.0,
    body_tok_groups: list[list[int]] | None = None,
    line_tok_groups: list[list[int]] | None = None,
    changed_lines: list[int] | None = None,
) -> tuple[list[float], bool]:
    """Allocate exact `budget` across `mask` with per-token cap and same-line waterfilling spill."""
    n_tok = len(mask)
    vals = [0.0] * n_tok
    if n_tok == 0 or budget <= 0.0:
        return vals, False

    cap = float(max_token_adv) if (max_token_adv is not None and float(max_token_adv) > 0.0) else float("inf")
    primary = [i for i, flag in enumerate(mask) if flag]
    if not primary:
        primary = [n_tok - 1]

    rem = float(budget)
    used: set[int] = set()
    spilled = False

    def _fill_bucket(indices: list[int]) -> None:
        nonlocal rem
        cand = [i for i in indices if i not in used]
        if rem <= 1e-12 or not cand:
            return
        per = rem / len(cand)
        if per <= cap:
            for i in cand:
                vals[i] += per
                used.add(i)
            rem = 0.0
        else:
            for i in cand:
                vals[i] += cap
                used.add(i)
                rem -= cap

    _fill_bucket(primary)
    if rem > 1e-9:
        spilled = True
        tier2: list[int] = []
        tier3: list[int] = []
        if body_tok_groups and line_tok_groups and changed_lines:
            b_set: set[int] = set()
            for l_idx in changed_lines:
                if 0 <= l_idx < len(body_tok_groups):
                    tier2.extend(body_tok_groups[l_idx])
                    b_set.update(body_tok_groups[l_idx])
                if 0 <= l_idx < len(line_tok_groups):
                    for ti in line_tok_groups[l_idx]:
                        if ti not in b_set:
                            tier3.append(ti)
        _fill_bucket(tier2)
        if rem > 1e-9:
            _fill_bucket(tier3)
        if rem > 1e-9:
            rest = [i for i in range(n_tok) if i not in used]
            _fill_bucket(rest)
        if rem > 1e-9:
            extra = rem / n_tok
            for i in range(n_tok):
                vals[i] += extra
            rem = 0.0

    return vals, spilled


def build_cmbc_aux_batch(
    batch: DataProto,
    extra_out: DataProto,
    pair_records: list[dict[str, Any]],
    tokenizer: Any,
    lambda_mem: float = 2.0,
    min_return_gap: float = 0.05,
    gap_norm: float = 1.0,
    diff_bg_weight: float = 0.0,
    credit_mode: str = "diff_token",
    pair_budget_norm: bool = False,
    allow_budget_spill: bool = False,
    max_token_adv: float = 6.0,
    temperature: float = 1.0,
    pad_divisor: int = 1,
) -> tuple[DataProto | None, dict[str, float]]:
    """Build `<memory>`-only auxiliary `DataProto` (`structured_credit`, `diff_token`, `whole_mem`, `winner_ce`)."""
    cmode = str(credit_mode or "diff_token").lower()
    if cmode not in ("structured_credit", "diff_token", "whole_mem", "winner_ce"):
        raise ValueError(f"Unsupported cmbc_credit_mode: {credit_mode!r}")
    main_prompts = batch.batch["prompts"]
    main_responses = batch.batch["responses"]
    main_input_ids = batch.batch["input_ids"]
    main_attn = batch.batch["attention_mask"]
    l_prompt = main_prompts.size(1)
    l_resp = main_responses.size(1)

    extra_prompts = extra_out.batch["prompts"]
    extra_responses = extra_out.batch["responses"]
    extra_input_ids = extra_out.batch["input_ids"]
    extra_attn = extra_out.batch["attention_mask"]

    has_loss_mask = "loss_mask" in batch.batch.keys()
    resp_mask_dtype = (
        batch.batch["response_mask"].dtype
        if "response_mask" in batch.batch.keys()
        else main_attn.dtype
    )

    bg = max(0.0, min(1.0, float(diff_bg_weight)))
    use_budget_norm = bool(pair_budget_norm)
    trig_prompts: list[torch.Tensor] = []
    trig_responses: list[torch.Tensor] = []
    trig_input_ids: list[torch.Tensor] = []
    trig_attn: list[torch.Tensor] = []
    trig_resp_mask: list[torch.Tensor] = []
    trig_advantages: list[torch.Tensor] = []
    trig_loss_mask: list[torch.Tensor] = []

    n_split_pairs = 0
    n_win_flip_pairs = 0
    n_speed_only_pairs = 0
    n_pure_delete_pairs = 0
    n_pure_insert_pairs = 0
    n_skip_below_gap = 0
    n_skip_not_credit_valid = 0
    n_skip_bad_span = 0
    n_boundary_anchored_pairs = 0
    n_spilled_sides = 0
    raw_budget_sum = 0.0
    eff_budget_sum = 0.0
    pos_tokens = 0
    neg_diff_tokens = 0
    neg_bg_tokens = 0
    pos_abs_adv_sum = 0.0
    neg_diff_abs_adv_sum = 0.0
    neg_bg_abs_adv_sum = 0.0
    max_abs_tok_adv = 0.0

    def _get_row_span(src: str, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]] | None:
        if src == "main":
            r_p = main_prompts[idx]
            r_r = main_responses[idx]
            r_in = main_input_ids[idx]
            r_at = main_attn[idx].clone()
        else:
            r_p = extra_prompts[idx]
            r_r = extra_responses[idx]
            r_in = extra_input_ids[idx]
            r_at = extra_attn[idx].clone()
        vlen = int(r_at[l_prompt:].sum().item())
        if vlen <= 0:
            return None
        r_ids = r_r[:vlen].tolist()
        span = find_memory_token_span(r_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
        if span is None:
            return None
        s_idx = max(0, min(int(span[0]), l_resp))
        e_idx = max(s_idx, min(int(span[1]), l_resp))
        if e_idx <= s_idx:
            return None
        return r_p, r_r, r_in, r_at, (s_idx, e_idx)

    for rec in pair_records:
        w_rel = float(rec.get("reliability_weight", 1.0))
        if (not bool(rec.get("credit_valid", True))) or w_rel <= 0.0:
            n_skip_not_credit_valid += 1
            continue
        g_main = float(rec["g_main"])
        g_alt = float(rec["g_alt"])
        gap = abs(g_main - g_alt)
        if gap < float(min_return_gap):
            n_skip_below_gap += 1
            continue

        if g_alt > g_main:
            win_ref = ("extra", int(rec["alt_extra_idx"]))
            lose_ref = ("main", int(rec["row_idx"]))
        else:
            win_ref = ("main", int(rec["row_idx"]))
            lose_ref = ("extra", int(rec["alt_extra_idx"]))

        win_data = _get_row_span(*win_ref)
        lose_data = _get_row_span(*lose_ref)
        if win_data is None or lose_data is None:
            n_skip_bad_span += 1
            continue

        win_p, win_r, win_in, win_at, (ws, we) = win_data
        lose_p, lose_r, lose_in, lose_at, (ls, le) = lose_data
        win_mem_ids = win_r[ws:we].tolist()
        lose_mem_ids = lose_r[ls:le].tolist()

        sc_info: dict[str, Any] | None = None
        if cmode == "structured_credit":
            sc_info = compute_structured_memory_credit_masks(win_mem_ids, lose_mem_ids, tokenizer)
            win_dmask = sc_info["win_mask"]
            lose_dmask = sc_info["lose_mask"]
            if sc_info["win_has_boundary"] or sc_info["lose_has_boundary"]:
                n_boundary_anchored_pairs += 1
        else:
            win_dmask = compute_token_diff_mask(win_mem_ids, lose_mem_ids)
            lose_dmask = compute_token_diff_mask(lose_mem_ids, win_mem_ids)

        conf = min(1.0, gap / max(1e-6, float(gap_norm)))
        adv_mag = float(lambda_mem) * w_rel * conf

        if cmode == "winner_ce":
            win_adv_vals = [adv_mag] * (we - ws)
            lose_adv_vals = [0.0] * (le - ls)
            emit_win = len(win_adv_vals) > 0
            emit_lose = False
        elif use_budget_norm:
            raw_budget = adv_mag
            raw_budget_sum += raw_budget
            if not bool(allow_budget_spill):
                # Zero-spill joint-capacity budget shared identically across `structured_credit` and `whole_mem`
                sc_cap = (
                    sc_info
                    if sc_info is not None
                    else compute_structured_memory_credit_masks(win_mem_ids, lose_mem_ids, tokenizer)
                )
                if cmode == "diff_token":
                    if win_dmask and not any(win_dmask):
                        win_dmask = list(win_dmask)
                        win_dmask[-1] = True
                    if lose_dmask and not any(lose_dmask):
                        lose_dmask = list(lose_dmask)
                        lose_dmask[-1] = True
                    cap_pos = max(1, sum(1 for x in win_dmask if x))
                    cap_neg = max(1, sum(1 for x in lose_dmask if x))
                else:
                    cap_pos = max(1, sum(1 for x in sc_cap["win_mask"] if x))
                    cap_neg = max(1, sum(1 for x in sc_cap["lose_mask"] if x))
                cap = float(max_token_adv) if (max_token_adv is not None and float(max_token_adv) > 0.0) else float("inf")
                pair_budget = min(raw_budget, cap * cap_pos, cap * cap_neg)
                eff_budget_sum += pair_budget
                if cmode == "whole_mem":
                    n_w = max(1, we - ws)
                    n_l = max(1, le - ls)
                    win_adv_vals = [pair_budget / n_w] * (we - ws)
                    lose_adv_vals = [pair_budget / n_l] * (le - ls)
                else:
                    n_act_w = max(1, sum(1 for x in win_dmask if x))
                    n_act_l = max(1, sum(1 for x in lose_dmask if x))
                    win_adv_vals = [(pair_budget / n_act_w) if flag else 0.0 for flag in win_dmask]
                    lose_adv_vals = [(pair_budget / n_act_l) if flag else 0.0 for flag in lose_dmask]
            else:
                pair_budget = raw_budget
                eff_budget_sum += pair_budget
                if cmode == "whole_mem":
                    n_w = max(1, we - ws)
                    n_l = max(1, le - ls)
                    win_adv_vals = [pair_budget / n_w] * (we - ws)
                    lose_adv_vals = [pair_budget / n_l] * (le - ls)
                else:
                    w_body = sc_info["win_body_tok_groups"] if sc_info is not None else None
                    w_line = sc_info["win_line_tok_groups"] if sc_info is not None else None
                    l_body = sc_info["lose_body_tok_groups"] if sc_info is not None else None
                    l_line = sc_info["lose_line_tok_groups"] if sc_info is not None else None
                    ch_lines = sc_info["changed_lines"] if sc_info is not None else None
                    win_adv_vals, w_spilled = _allocate_budget_weights(
                        win_dmask, pair_budget, max_token_adv=max_token_adv,
                        body_tok_groups=w_body, line_tok_groups=w_line, changed_lines=ch_lines,
                    )
                    lose_adv_vals, l_spilled = _allocate_budget_weights(
                        lose_dmask, pair_budget, max_token_adv=max_token_adv,
                        body_tok_groups=l_body, line_tok_groups=l_line, changed_lines=ch_lines,
                    )
                    if w_spilled:
                        n_spilled_sides += 1
                    if l_spilled:
                        n_spilled_sides += 1
            emit_win = (we - ws) > 0
            emit_lose = (le - ls) > 0
        else:
            if cmode == "whole_mem":
                win_weights = [1.0] * (we - ws)
                lose_weights = [1.0] * (le - ls)
            else:
                win_weights = [1.0 if win_dmask[t_idx] else bg for t_idx in range(we - ws)]
                lose_weights = [1.0 if lose_dmask[t_idx] else bg for t_idx in range(le - ls)]
            raw_win_sum = float(sum(win_weights))
            raw_lose_sum = float(sum(lose_weights))
            if raw_win_sum <= 0.0 and raw_lose_sum <= 0.0:
                n_skip_bad_span += 1
                continue

            emit_win = raw_win_sum > 0.0
            emit_lose = raw_lose_sum > 0.0
            if emit_win and emit_lose:
                target_sum = 0.5 * (raw_win_sum + raw_lose_sum)
                s_win = min(1.5, target_sum / raw_win_sum)
                s_lose = min(1.5, target_sum / raw_lose_sum)
                common_sum = min(s_win * raw_win_sum, s_lose * raw_lose_sum)
                scale_win = common_sum / raw_win_sum
                scale_lose = common_sum / raw_lose_sum
            elif emit_lose:
                scale_win = 0.0
                scale_lose = 1.0
                n_pure_delete_pairs += 1
            else:
                scale_win = 1.0
                scale_lose = 0.0
                n_pure_insert_pairs += 1
            win_adv_vals = [adv_mag * scale_win * w for w in win_weights]
            lose_adv_vals = [adv_mag * scale_lose * w for w in lose_weights]

        rows_to_emit: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        if emit_win:
            win_at[l_prompt + we :] = 0
            win_rmask = torch.zeros((l_resp,), dtype=resp_mask_dtype)
            win_rmask[ws:we] = 1
            win_adv = torch.zeros((l_resp,), dtype=torch.float32)
            for t_idx, val in enumerate(win_adv_vals):
                if val != 0.0:
                    win_adv[ws + t_idx] = val
                    pos_tokens += 1
                    pos_abs_adv_sum += abs(val)
                    if abs(val) > max_abs_tok_adv:
                        max_abs_tok_adv = abs(val)
            rows_to_emit.append((win_p, win_r, win_in, win_at, win_rmask, win_adv))

        if emit_lose:
            lose_at[l_prompt + le :] = 0
            lose_rmask = torch.zeros((l_resp,), dtype=resp_mask_dtype)
            lose_rmask[ls:le] = 1
            lose_adv = torch.zeros((l_resp,), dtype=torch.float32)
            for t_idx, mag in enumerate(lose_adv_vals):
                val = -mag
                if val != 0.0:
                    lose_adv[ls + t_idx] = val
                    if abs(val) > max_abs_tok_adv:
                        max_abs_tok_adv = abs(val)
                    if use_budget_norm or lose_dmask[t_idx]:
                        neg_diff_tokens += 1
                        neg_diff_abs_adv_sum += abs(val)
                    else:
                        neg_bg_tokens += 1
                        neg_bg_abs_adv_sum += abs(val)
            rows_to_emit.append((lose_p, lose_r, lose_in, lose_at, lose_rmask, lose_adv))

        for r_p, r_r, r_in, r_at, r_mask, r_adv in rows_to_emit:
            trig_prompts.append(r_p)
            trig_responses.append(r_r)
            trig_input_ids.append(r_in)
            trig_attn.append(r_at)
            trig_resp_mask.append(r_mask)
            trig_advantages.append(r_adv)
            if has_loss_mask:
                r_lm = r_at.clone()
                r_lm[l_prompt:] = r_mask.to(r_lm.dtype)
                trig_loss_mask.append(r_lm)

        n_split_pairs += 1
        won_m = bool(rec.get("won_main", g_main > 0.0))
        won_a = bool(rec.get("won_alt", g_alt > 0.0))
        if won_m != won_a:
            n_win_flip_pairs += 1
        elif won_m and won_a:
            n_speed_only_pairs += 1

    aux_triggered_tokens = int(sum(int(rm.sum().item()) for rm in trig_resp_mask))
    total_neg_active = neg_diff_tokens + neg_bg_tokens
    metrics: dict[str, float] = {
        "mem_branch/n_branched": float(len(pair_records)),
        "mem_branch/n_triggered": float(n_split_pairs),
        "mem_branch/trigger_rate": float(n_split_pairs / max(1, len(pair_records))),
        "mem_branch/aux_triggered_tokens": float(aux_triggered_tokens),
        "mem_branch/aux_pos_pulled_tokens": float(pos_tokens),
        "mem_branch/aux_penalized_tokens": float(neg_diff_tokens),
        "mem_branch/signal_aux_pos_abs_adv_sum": float(pos_abs_adv_sum),
        "mem_branch/signal_aux_neg_diff_tokens": float(neg_diff_tokens),
        "mem_branch/signal_aux_neg_diff_abs_adv_sum": float(neg_diff_abs_adv_sum),
        "mem_branch/signal_aux_neg_bg_tokens": float(neg_bg_tokens),
        "mem_branch/signal_aux_neg_bg_abs_adv_sum": float(neg_bg_abs_adv_sum),
        "cmbc/n_split_pairs": float(n_split_pairs),
        "cmbc/n_win_flip_pairs": float(n_win_flip_pairs),
        "cmbc/n_speed_only_pairs": float(n_speed_only_pairs),
        "cmbc/n_pure_delete_pairs": float(n_pure_delete_pairs),
        "cmbc/n_pure_insert_pairs": float(n_pure_insert_pairs),
        "cmbc/n_skip_below_gap": float(n_skip_below_gap),
        "cmbc/n_skip_not_credit_valid": float(n_skip_not_credit_valid),
        "cmbc/n_skip_bad_span": float(n_skip_bad_span),
        "cmbc/n_boundary_anchored_pairs": float(n_boundary_anchored_pairs),
        "cmbc/n_spilled_sides": float(n_spilled_sides),
        "cmbc/budget_clipped_frac": (
            float(max(0.0, raw_budget_sum - eff_budget_sum) / raw_budget_sum) if raw_budget_sum > 0.0 else 0.0
        ),
        "cmbc/mean_win_active_tokens": float(pos_tokens / n_split_pairs) if n_split_pairs > 0 else 0.0,
        "cmbc/mean_lose_active_tokens": float(total_neg_active / n_split_pairs) if n_split_pairs > 0 else 0.0,
        "cmbc/max_abs_token_adv": float(max_abs_tok_adv),
    }

    n_aux_real = len(trig_prompts)
    if n_aux_real == 0:
        metrics["mem_branch/aux_rows_in_actor"] = 0.0
        metrics["mem_branch/aux_pad_rows"] = 0.0
        return None, metrics

    aux_prompts = torch.stack(trig_prompts, dim=0)
    aux_responses = torch.stack(trig_responses, dim=0)
    aux_input_ids = torch.stack(trig_input_ids, dim=0)
    aux_attn = torch.stack(trig_attn, dim=0)
    aux_resp_mask = torch.stack(trig_resp_mask, dim=0)
    aux_advantages = torch.stack(trig_advantages, dim=0)
    aux_loss_mask = torch.stack(trig_loss_mask, dim=0) if has_loss_mask else None

    n_pad = (pad_divisor - (n_aux_real % pad_divisor)) % pad_divisor if pad_divisor > 1 else 0
    if n_pad > 0:
        pad_p = aux_prompts[:1].repeat(n_pad, 1)
        pad_r = aux_responses[:1].repeat(n_pad, 1)
        pad_in = aux_input_ids[:1].repeat(n_pad, 1)
        pad_at = aux_attn[:1].repeat(n_pad, 1).clone()
        pad_at[:, l_prompt:] = 0
        pad_rmask = torch.zeros((n_pad, l_resp), dtype=aux_resp_mask.dtype)
        pad_adv = torch.zeros((n_pad, l_resp), dtype=torch.float32)

        aux_prompts = torch.cat([aux_prompts, pad_p], dim=0)
        aux_responses = torch.cat([aux_responses, pad_r], dim=0)
        aux_input_ids = torch.cat([aux_input_ids, pad_in], dim=0)
        aux_attn = torch.cat([aux_attn, pad_at], dim=0)
        aux_resp_mask = torch.cat([aux_resp_mask, pad_rmask], dim=0)
        aux_advantages = torch.cat([aux_advantages, pad_adv], dim=0)
        if aux_loss_mask is not None:
            aux_loss_mask = torch.cat([aux_loss_mask, pad_at.clone()], dim=0)

    assert int(aux_resp_mask.sum().item()) == aux_triggered_tokens
    aux_pos = compute_position_id_with_mask(aux_attn)
    aux_tensors: dict[str, torch.Tensor] = {
        "prompts": aux_prompts,
        "responses": aux_responses,
        "input_ids": aux_input_ids,
        "attention_mask": aux_attn,
        "response_mask": aux_resp_mask,
        "position_ids": aux_pos,
        "advantages": aux_advantages,
    }
    if aux_loss_mask is not None:
        aux_tensors["loss_mask"] = aux_loss_mask

    metrics["mem_branch/aux_rows_in_actor"] = float(aux_prompts.size(0))
    metrics["mem_branch/aux_pad_rows"] = float(n_pad)

    aux_batch = DataProto.from_dict(
        tensors=aux_tensors,
        meta_info={
            "temperature": float(temperature),
            "global_token_num": torch.sum(aux_attn, dim=-1).tolist(),
        },
    )
    return aux_batch, metrics


def run_cmbc_step(
    batch: DataProto,
    generate_fn: Callable[[DataProto], DataProto],
    tokenizer: Any,
    mb_cfg: dict[str, Any] | Any,
    max_prompt_length: int,
    max_env_steps: int = 30,
    history_length: int = 2,
    lambda_mem: float = 2.0,
    temperature: float = 1.0,
    pad_divisor: int = 1,
    seed: int = 0,
    replayer_factory: Callable[[str, int, int], Any] | None = None,
    projection_fn: Callable[[list[str], list[list[str]]], tuple[list[str], list[int]]] | None = None,
    memory_schema: str = "v2",
) -> tuple[DataProto | None, dict[str, float]]:
    """Run one complete CMBC branch-select -> self-memory sample -> counterfactual rollout -> aux-batch pass."""
    t0 = time.perf_counter()
    metrics: dict[str, float] = {}
    schema_str = str(memory_schema or "v2")
    verb_frac_cfg = mb_cfg.get("cmbc_verbatim_quota_frac", None)
    mut_frac_cfg = mb_cfg.get("cmbc_mutated_quota_frac", None)
    branch_points = select_cmbc_branch_points(
        batch=batch,
        tokenizer=tokenizer,
        max_branches=int(mb_cfg.get("cmbc_max_branches", 24)),
        min_turn=int(mb_cfg.get("cmbc_min_turn", 3)),
        max_turn=int(mb_cfg.get("cmbc_max_turn", 22)),
        max_env_steps=int(max_env_steps),
        min_remaining_steps=int(mb_cfg.get("cmbc_min_remaining_steps", 8)),
        stall_quota_frac=float(mb_cfg.get("cmbc_stall_quota_frac", 0.6)),
        verbatim_quota_frac=(float(verb_frac_cfg) if verb_frac_cfg is not None else None),
        mutated_quota_frac=(float(mut_frac_cfg) if mut_frac_cfg is not None else None),
        seed=int(seed),
        stats_out=metrics,
        memory_schema=schema_str,
    )
    if not branch_points:
        metrics.update(
            {
                "mem_branch/n_branched": 0.0,
                "mem_branch/n_triggered": 0.0,
                "mem_branch/trigger_rate": 0.0,
                "mem_branch/aux_triggered_tokens": 0.0,
                "mem_branch/aux_rows_in_actor": 0.0,
                "mem_branch/aux_pad_rows": 0.0,
                "mem_branch/signal_aux_pos_abs_adv_sum": 0.0,
                "mem_branch/signal_aux_neg_diff_abs_adv_sum": 0.0,
                "mem_branch/signal_aux_neg_bg_abs_adv_sum": 0.0,
                "cmbc/n_passed_diff_filter": 0.0,
                "cmbc/mean_mem_diff_ratio": 0.0,
                "cmbc/wall_sec": float(time.perf_counter() - t0),
            }
        )
        return None, metrics

    num_alt = max(1, int(mb_cfg.get("cmbc_num_alt", 2)))
    sel_indices = [int(bp["row_idx"]) for bp in branch_points]
    branch_gen = build_branch_gen_batch(
        batch=batch,
        sel_indices=sel_indices,
        num_extra=num_alt,
        tokenizer=tokenizer,
    )
    extra_out = generate_fn(branch_gen)

    pairs = filter_cmbc_alt_memories(
        branch_points=branch_points,
        extra_out=extra_out,
        num_alt=num_alt,
        tokenizer=tokenizer,
        min_mem_diff=float(mb_cfg.get("cmbc_min_mem_diff", 0.15)),
        diff_filter_mode=str(mb_cfg.get("cmbc_diff_filter_mode", "substantive")),
        stats_out=metrics,
        memory_schema=schema_str,
        forbid_goal_drift=bool(mb_cfg.get("cmbc_forbid_goal_drift", True)),
        max_fact_edits=int(mb_cfg.get("cmbc_max_fact_edits", 3)),
    )
    if not pairs:
        metrics.update(
            {
                "mem_branch/n_branched": 0.0,
                "mem_branch/n_triggered": 0.0,
                "mem_branch/trigger_rate": 0.0,
                "mem_branch/aux_triggered_tokens": 0.0,
                "mem_branch/aux_rows_in_actor": 0.0,
                "mem_branch/aux_pad_rows": 0.0,
                "mem_branch/signal_aux_pos_abs_adv_sum": 0.0,
                "mem_branch/signal_aux_neg_diff_abs_adv_sum": 0.0,
                "mem_branch/signal_aux_neg_bg_abs_adv_sum": 0.0,
                "cmbc/wall_sec": float(time.perf_counter() - t0),
            }
        )
        return None, metrics

    # Reuse exact main training prompt tokens at offset=0 so both arms share identical context budget.
    main_prompts = batch.batch["prompts"]
    l_p = main_prompts.size(1)
    main_p_attn = batch.batch["attention_mask"][:, :l_p]
    base_prompts_by_row: dict[int, list[int]] = {}
    for p in pairs:
        r_idx = int(p["row_idx"])
        if r_idx not in base_prompts_by_row:
            base_prompts_by_row[r_idx] = main_prompts[r_idx][main_p_attn[r_idx].bool()].tolist()

    min_ret_gap = float(mb_cfg.get("cmbc_min_return_gap", 0.05))
    pair_records, rollout_metrics = run_cmbc_counterfactual_rollouts(
        pairs=pairs,
        generate_fn=generate_fn,
        tokenizer=tokenizer,
        max_prompt_length=int(max_prompt_length),
        max_env_steps=int(max_env_steps),
        history_length=int(history_length),
        horizon=int(mb_cfg.get("cmbc_horizon", 30)),
        gamma=float(mb_cfg.get("cmbc_gamma", 0.95)),
        do_sample=bool(mb_cfg.get("cmbc_do_sample_continuation", False)),
        replayer_factory=replayer_factory,
        projection_fn=projection_fn,
        seed=int(seed),
        base_prompts_by_row=base_prompts_by_row,
        swap_confirm=bool(mb_cfg.get("cmbc_swap_confirm", False)),
        min_return_gap=min_ret_gap,
        memory_schema=str(memory_schema or "v2"),
        speed_tier_weight=float(mb_cfg.get("cmbc_speed_tier_weight", 0.0)),
        mixed_tier_weight=float(mb_cfg.get("cmbc_mixed_tier_weight", 0.0)),
    )
    credit_mode_str = str(mb_cfg.get("cmbc_credit_mode", "diff_token"))
    pair_budget_norm = bool(mb_cfg.get("cmbc_pair_budget_norm", False))
    allow_budget_spill = bool(mb_cfg.get("cmbc_allow_budget_spill", False))
    max_token_adv = float(mb_cfg.get("cmbc_max_token_adv", 6.0))
    metrics.update(rollout_metrics)
    logged_pairs = 0
    for rec in pair_records:
        if (not bool(rec.get("credit_valid", True))) or abs(float(rec["g_alt"]) - float(rec["g_main"])) < min_ret_gap:
            continue
        m_flat = " | ".join(str(rec["main_mem_text"]).splitlines())
        a_flat = " | ".join(str(rec["alt_mem_text"]).splitlines())
        diff_dbg = ""
        if credit_mode_str.lower() == "structured_credit":
            r_idx = int(rec["row_idx"])
            e_idx = int(rec["alt_extra_idx"])
            l_p_m = batch.batch["prompts"].size(1)
            v_m = int(batch.batch["attention_mask"][r_idx, l_p_m:].sum().item())
            v_a = int(extra_out.batch["attention_mask"][e_idx, l_p_m:].sum().item())
            ids_m = batch.batch["responses"][r_idx, :v_m].tolist()
            ids_a = extra_out.batch["responses"][e_idx, :v_a].tolist()
            sp_m = find_memory_token_span(ids_m, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
            sp_a = find_memory_token_span(ids_a, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
            if sp_m is not None and sp_a is not None:
                m_mem_ids = ids_m[sp_m[0] : sp_m[1]]
                a_mem_ids = ids_a[sp_a[0] : sp_a[1]]
                if float(rec["g_alt"]) > float(rec["g_main"]):
                    sc = compute_structured_memory_credit_masks(a_mem_ids, m_mem_ids, tokenizer)
                    pos_toks = [tokenizer.decode([tid], skip_special_tokens=False) for tid, fl in zip(a_mem_ids, sc["win_mask"]) if fl]
                    neg_toks = [tokenizer.decode([tid], skip_special_tokens=False) for tid, fl in zip(m_mem_ids, sc["lose_mask"]) if fl]
                else:
                    sc = compute_structured_memory_credit_masks(m_mem_ids, a_mem_ids, tokenizer)
                    pos_toks = [tokenizer.decode([tid], skip_special_tokens=False) for tid, fl in zip(m_mem_ids, sc["win_mask"]) if fl]
                    neg_toks = [tokenizer.decode([tid], skip_special_tokens=False) for tid, fl in zip(a_mem_ids, sc["lose_mask"]) if fl]
                diff_dbg = f" || pos_toks={pos_toks} || neg_toks={neg_toks}"
        print(
            f"[CMBC-PAIR] t={rec['t_start']} pool={rec['trigger_pool']} tier={rec.get('outcome_tier')} "
            f"div_off={rec.get('first_diverge_offset')} n_fe={rec.get('n_fact_edits')} "
            f"p1=({rec.get('p1_won_main')},{rec.get('p1_won_alt')}) p2=({rec.get('p2_won_main')},{rec.get('p2_won_alt')}) "
            f"G=({rec['g_main']:.4f},{rec['g_alt']:.4f}){diff_dbg} || M_main={m_flat} || M_alt={a_flat}",
            flush=True,
        )
        logged_pairs += 1
        if logged_pairs >= 6:
            break

    aux_batch, aux_metrics = build_cmbc_aux_batch(
        batch=batch,
        extra_out=extra_out,
        pair_records=pair_records,
        tokenizer=tokenizer,
        lambda_mem=float(lambda_mem),
        min_return_gap=min_ret_gap,
        gap_norm=float(mb_cfg.get("cmbc_gap_norm", 1.0)),
        diff_bg_weight=float(mb_cfg.get("cmbc_diff_bg_weight", 0.0)),
        credit_mode=credit_mode_str,
        pair_budget_norm=pair_budget_norm,
        allow_budget_spill=allow_budget_spill,
        max_token_adv=max_token_adv,
        temperature=float(temperature),
        pad_divisor=int(pad_divisor),
    )
    metrics.update(aux_metrics)
    metrics["cmbc/wall_sec"] = float(time.perf_counter() - t0)
    return aux_batch, metrics
