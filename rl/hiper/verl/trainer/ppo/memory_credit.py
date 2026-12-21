"""Domain-agnostic Decoupled Memory-Anchored Counterfactual Credit Assignment (DMCA)."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any

import numpy as np
import torch
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


_MEMORY_CLOSE_RE = re.compile(r"</memory>", re.IGNORECASE)
_MEMORY_BLOCK_RE = re.compile(r"<memory>(.*?)</memory>", re.IGNORECASE | re.DOTALL)
_PREV_MEMORY_SECTION_RE = re.compile(
    r"Your previous working memory:\n.*?\n(?=You are now at step |\n|$)",
    re.DOTALL,
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "no",
        "none",
        "not",
        "of",
        "on",
        "or",
        "state",
        "facts",
        "checked",
        "remaining",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)


def strip_previous_memory_section(prompt_text: str, prev_memory: str = "") -> str:
    """Remove the carried previous-memory block from a Self-Memory user prompt."""
    if not prompt_text:
        return ""
    prev_clean = (prev_memory or "").strip()
    if prev_clean:
        exact_block = f"Your previous working memory:\n{prev_clean}\n"
        if exact_block in prompt_text:
            return prompt_text.replace(exact_block, "", 1)
    stripped = _PREV_MEMORY_SECTION_RE.sub("", prompt_text, count=1)
    if prev_clean and stripped == prompt_text and prev_clean in prompt_text:
        stripped = prompt_text.replace(prev_clean, "", 1)
    return stripped


def find_memory_token_span(
    resp_ids: list[int],
    tokenizer: Any,
    max_content_chars: int = 0,
) -> tuple[int, int] | None:
    """Find token span `[start_tok, end_tok)` covering `<memory>...</memory>` in `resp_ids`.

    When `max_content_chars > 0`, `end_tok` stops at the prefix of the `<memory>` body
    retained by environment truncation so scorers/diffs ignore unseen tail characters.
    """
    if not resp_ids:
        return None
    full_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
    match = _MEMORY_BLOCK_RE.search(full_text)
    if match is None:
        return None

    start_char = match.start()
    end_char = match.end()
    if max_content_chars > 0:
        inner_raw = match.group(1)
        stripped = inner_raw.strip()
        if len(stripped) > max_content_chars:
            leading_ws = len(inner_raw) - len(inner_raw.lstrip())
            kept = (
                stripped[: max_content_chars - 3].rstrip()
                if max_content_chars > 3
                else stripped[:max_content_chars]
            )
            end_char = match.start(1) + leading_ws + len(kept)

    if start_char <= 0:
        start_tok = 0
    else:
        lo_s, hi_s = 0, len(resp_ids) - 1
        start_tok = len(resp_ids)
        while lo_s <= hi_s:
            mid = (lo_s + hi_s) // 2
            prefix_len = len(tokenizer.decode(resp_ids[: mid + 1], skip_special_tokens=False))
            if prefix_len > start_char:
                start_tok = mid
                hi_s = mid - 1
            else:
                lo_s = mid + 1
        if start_tok >= len(resp_ids):
            return None

    lo_e, hi_e = max(1, start_tok + 1), len(resp_ids)
    end_tok: int | None = None
    while lo_e <= hi_e:
        mid = (lo_e + hi_e) // 2
        prefix_len = len(tokenizer.decode(resp_ids[:mid], skip_special_tokens=False))
        if prefix_len >= end_char:
            end_tok = mid
            hi_e = mid - 1
        else:
            lo_e = mid + 1

    if end_tok is None or end_tok <= start_tok:
        return None
    return start_tok, end_tok


def find_memory_split_token_idx(resp_ids: list[int], tokenizer: Any) -> int | None:
    """Find the exact token index right after `</memory>` in `resp_ids`."""
    if not resp_ids:
        return None
    full_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
    match = _MEMORY_CLOSE_RE.search(full_text)
    if match is None:
        return None
    target_char_len = match.end()
    lo, hi = 1, len(resp_ids)
    ans: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        prefix_len = len(tokenizer.decode(resp_ids[:mid], skip_special_tokens=False))
        if prefix_len >= target_char_len:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


def _get_pad_token_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        return int(pad_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return int(eos_id)
    return 0


def build_counterfactual_memory_batch(
    batch: DataProto,
    tokenizer: Any,
    mem_placeholder: str = "<memory>\nnone\n</memory>",
) -> tuple[DataProto, dict[str, Any]]:
    """Build a counterfactual batch with memory stripped/replaced while keeping decision tokens identical."""
    prompts = batch.batch["prompts"]
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    response_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -responses.size(1) :]
    )

    bsz, l_prompt = prompts.shape
    l_resp = responses.size(1)
    pad_id = _get_pad_token_id(tokenizer)
    prompt_texts = batch.non_tensor_batch.get("prompt_text")
    prev_memories = batch.non_tensor_batch.get("prev_memory")

    cf_mem_prefix_ids = tokenizer.encode(mem_placeholder, add_special_tokens=False)
    p = len(cf_mem_prefix_ids)

    cf_prompts = torch.full((bsz, l_prompt), pad_id, dtype=prompts.dtype, device=prompts.device)
    cf_prompt_mask = torch.zeros((bsz, l_prompt), dtype=attention_mask.dtype, device=attention_mask.device)
    cf_responses = torch.full((bsz, l_resp), pad_id, dtype=responses.dtype, device=responses.device)
    cf_resp_mask = torch.zeros((bsz, l_resp), dtype=attention_mask.dtype, device=attention_mask.device)

    mem_token_mask = torch.zeros((bsz, l_resp), dtype=torch.float32, device=response_mask.device)
    act_token_mask = torch.zeros((bsz, l_resp), dtype=torch.float32, device=response_mask.device)
    split_indices: list[int] = [0] * bsz
    valid_lengths: list[int] = [0] * bsz
    cf_valid: list[bool] = [False] * bsz

    orig_prompt_mask = attention_mask[:, :l_prompt]
    for i in range(bsz):
        valid_len = int(response_mask[i].sum().item())
        valid_lengths[i] = valid_len
        resp_ids = responses[i, :valid_len].tolist() if valid_len > 0 else []
        split_tok = find_memory_split_token_idx(resp_ids, tokenizer)

        if split_tok is None or split_tok >= valid_len or valid_len - split_tok <= 0 or p >= l_resp:
            cf_prompts[i] = prompts[i]
            cf_prompt_mask[i] = orig_prompt_mask[i]
            cf_responses[i] = responses[i]
            cf_resp_mask[i] = response_mask[i]
            act_token_mask[i] = response_mask[i].to(torch.float32)
            continue

        split_indices[i] = split_tok
        cf_valid[i] = True
        mem_token_mask[i, :split_tok] = response_mask[i, :split_tok].to(torch.float32)
        act_token_mask[i, split_tok:valid_len] = response_mask[i, split_tok:valid_len].to(torch.float32)

        if prompt_texts is not None:
            raw_user_text = str(prompt_texts[i])
            prev_mem = str(prev_memories[i]) if prev_memories is not None else ""
            cf_user_text = strip_previous_memory_section(raw_user_text, prev_mem)
            if cf_user_text == raw_user_text:
                cf_prompts[i] = prompts[i]
                cf_prompt_mask[i] = orig_prompt_mask[i]
                cf_prompt_ids = None
            else:
                cf_chat_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": cf_user_text}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                cf_prompt_ids = tokenizer.encode(cf_chat_prompt, add_special_tokens=False)
        else:
            valid_prompt_ids = prompts[i][orig_prompt_mask[i].bool()].tolist()
            decoded_prompt = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)
            stripped_prompt = strip_previous_memory_section(
                decoded_prompt,
                str(prev_memories[i]) if prev_memories is not None else "",
            )
            cf_prompt_ids = tokenizer.encode(stripped_prompt, add_special_tokens=False)

        if cf_prompt_ids is not None:
            if len(cf_prompt_ids) > l_prompt:
                cf_prompt_ids = cf_prompt_ids[-l_prompt:]
            plen = len(cf_prompt_ids)
            if plen > 0:
                cf_prompts[i, l_prompt - plen :] = torch.tensor(
                    cf_prompt_ids, dtype=prompts.dtype, device=prompts.device
                )
                cf_prompt_mask[i, l_prompt - plen :] = 1

        cf_resp_ids = (cf_mem_prefix_ids + resp_ids[split_tok:])[:l_resp]
        rlen = len(cf_resp_ids)
        if rlen > 0:
            cf_responses[i, :rlen] = torch.tensor(cf_resp_ids, dtype=responses.dtype, device=responses.device)
            cf_resp_mask[i, :rlen] = 1

    cf_input_ids = torch.cat([cf_prompts, cf_responses], dim=1)
    cf_attention_mask = torch.cat([cf_prompt_mask, cf_resp_mask], dim=1)
    cf_position_ids = compute_position_id_with_mask(cf_attention_mask)

    cf_batch = DataProto.from_dict(
        tensors={
            "input_ids": cf_input_ids,
            "attention_mask": cf_attention_mask,
            "position_ids": cf_position_ids,
            "responses": cf_responses,
        },
        meta_info={"global_token_num": torch.sum(cf_attention_mask, dim=-1).tolist()},
    )
    info = {
        "mem_token_mask": mem_token_mask,
        "act_token_mask": act_token_mask,
        "split_indices": split_indices,
        "valid_lengths": valid_lengths,
        "cf_valid": cf_valid,
        "cf_prefix_len": p,
    }
    return cf_batch, info


def compute_counterfactual_memory_gains(
    old_log_probs: torch.Tensor,
    cf_log_probs: torch.Tensor,
    split_indices: list[int],
    valid_lengths: list[int],
    cf_valid: list[bool],
    cf_prefix_len: int,
    traj_uid: np.ndarray,
    turn_idx: np.ndarray,
    gamma_cf: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure immediate and one-step counterfactual log-prob utility of memory for decision tokens."""
    bsz, l_resp = old_log_probs.shape
    cf_resp_len = cf_log_probs.size(1)
    delta_mem = torch.zeros(bsz, dtype=torch.float32, device=old_log_probs.device)

    for i in range(bsz):
        if not cf_valid[i]:
            continue
        split_tok = split_indices[i]
        k = min(valid_lengths[i] - split_tok, l_resp - split_tok, cf_resp_len - cf_prefix_len)
        if k <= 0:
            continue
        ll_with = old_log_probs[i, split_tok : split_tok + k].to(torch.float32).mean()
        ll_cf = cf_log_probs[i, cf_prefix_len : cf_prefix_len + k].to(torch.float32).mean()
        delta_mem[i] = ll_with - ll_cf

    step_index: dict[tuple[str, int], int] = {}
    for i in range(bsz):
        step_index[(str(traj_uid[i]), int(turn_idx[i]))] = i

    u_mem = delta_mem.clone()
    if gamma_cf != 0.0:
        for i in range(bsz):
            next_idx = step_index.get((str(traj_uid[i]), int(turn_idx[i]) + 1))
            if next_idx is not None and cf_valid[next_idx]:
                u_mem[i] = delta_mem[i] + gamma_cf * delta_mem[next_idx]

    return delta_mem, u_mem


def compute_memory_credit_gates(
    u_mem: torch.Tensor,
    cf_valid: list[bool],
    uid: np.ndarray,
    coef: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute bounded per-prompt relative credit gates centered near 1.0."""
    bsz = u_mem.size(0)
    gates = torch.ones(bsz, dtype=torch.float32, device=u_mem.device)
    if coef <= 0.0:
        return gates

    uid_groups: dict[Any, list[int]] = defaultdict(list)
    for i in range(bsz):
        if cf_valid[i]:
            uid_groups[uid[i]].append(i)

    for indices in uid_groups.values():
        if len(indices) < 2:
            continue
        vals = u_mem[indices]
        std = vals.std(unbiased=True)
        if float(std.item()) <= eps:
            continue
        z = (vals - vals.mean()) / (std + eps)
        gates[indices] = 1.0 + coef * torch.tanh(z)

    return gates


def compute_discounted_step_returns(
    raw_scores: torch.Tensor,
    episode_rewards: np.ndarray,
    episode_lengths: np.ndarray,
    traj_uid: np.ndarray,
    turn_idx: np.ndarray,
    gamma: float = 0.95,
) -> torch.Tensor:
    """Compute discounted step returns from terminal episode outcomes and per-step penalties."""
    bsz = raw_scores.size(0)
    returns = torch.zeros(bsz, dtype=raw_scores.dtype, device=raw_scores.device)
    by_traj: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(bsz):
        by_traj[str(traj_uid[i])].append((int(turn_idx[i]), i))

    for items in by_traj.values():
        items.sort(key=lambda pair: pair[0])
        last_turn, last_row = items[-1]
        ep_r = float(episode_rewards[last_row])
        t_ep = max(int(round(float(episode_lengths[last_row]))), last_turn + 1)
        step_pens = [float(raw_scores[row].item()) - float(episode_rewards[row]) for _, row in items]

        for pos_k, (turn_k, row_k) in enumerate(items):
            val = ep_r * (gamma ** max(0, t_ep - 1 - turn_k))
            for pos_j in range(pos_k, len(items)):
                turn_j = items[pos_j][0]
                val += (gamma ** (turn_j - turn_k)) * step_pens[pos_j]
            returns[row_k] = val

    return returns


def _tokenize_memory_text(text: str) -> list[str]:
    """Extract section-aware unigram + adjacent entity tokens (100% domain-agnostic)."""
    tokens: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lower()
        if not line:
            continue
        section = "body"
        if ":" in line:
            head, rest = line.split(":", 1)
            head_tok = "_".join(_WORD_TOKEN_RE.findall(head))
            if head_tok in {"state", "facts", "checked", "remaining"}:
                section = head_tok
                line = rest
        words = [w for w in _WORD_TOKEN_RE.findall(line) if w not in _STOPWORDS]
        for w in words:
            tokens.append(f"{section}:{w}")
        for a, b in zip(words, words[1:]):
            tokens.append(f"{section}:{a}_{b}")
    return tokens


def _l2_normalize_sparse(weights: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in weights.values()))
    if norm <= 1e-12:
        return {}
    inv = 1.0 / norm
    return {k: v * inv for k, v in weights.items()}


def _cosine_sparse(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(v * vec_b[k] for k, v in vec_a.items() if k in vec_b)


def cluster_memory_anchors(
    uid: np.ndarray,
    prev_memory: np.ndarray,
    anchor_obs: np.ndarray | None = None,
    turn_idx: np.ndarray | None = None,
    sim_threshold: float = 0.55,
    traj_index: np.ndarray | None = None,
) -> tuple[list[list[int]], dict[str, float]]:
    """Cluster trajectory steps within each prompt group by semantic memory similarity."""
    bsz = len(uid)
    by_uid: dict[Any, list[int]] = defaultdict(list)
    for i in range(bsz):
        by_uid[uid[i]].append(i)

    def _is_multi_traj(grp: list[int]) -> bool:
        if traj_index is None:
            return len(grp) > 1
        return len({traj_index[r] for r in grp}) >= 2

    all_groups: list[list[int]] = []
    multi_traj_steps = 0

    for uid_val in by_uid:
        indices = by_uid[uid_val]
        init_buckets: dict[str, list[int]] = defaultdict(list)
        non_empty_rows: list[int] = []

        for r in indices:
            mem_str = str(prev_memory[r] or "").strip()
            if not mem_str:
                obs_key = str(anchor_obs[r]) if anchor_obs is not None else ""
                init_buckets[obs_key].append(r)
            else:
                non_empty_rows.append(r)

        for grp in init_buckets.values():
            all_groups.append(grp)
            if _is_multi_traj(grp):
                multi_traj_steps += len(grp)

        if not non_empty_rows:
            continue

        non_empty_rows.sort(key=lambda r: (int(turn_idx[r]) if turn_idx is not None else 0, r))
        doc_tokens: dict[int, Counter[str]] = {}
        df: Counter[str] = Counter()
        for r in non_empty_rows:
            counts = Counter(_tokenize_memory_text(str(prev_memory[r])))
            doc_tokens[r] = counts
            for tok in counts:
                df[tok] += 1

        n_docs = len(non_empty_rows)
        doc_vecs: dict[int, dict[str, float]] = {}
        for r in non_empty_rows:
            weighted = {
                tok: float(cnt) * (math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0)
                for tok, cnt in doc_tokens[r].items()
            }
            doc_vecs[r] = _l2_normalize_sparse(weighted)

        clusters: list[dict[str, Any]] = []
        for r in non_empty_rows:
            vec = doc_vecs[r]
            best_c = -1
            best_sim = -1.0
            for c_idx, cluster in enumerate(clusters):
                sim = _cosine_sparse(vec, cluster["centroid"])
                if sim >= sim_threshold and sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
            if best_c == -1:
                clusters.append({"members": [r], "sum_vec": dict(vec), "centroid": dict(vec)})
            else:
                cluster = clusters[best_c]
                cluster["members"].append(r)
                sum_vec = cluster["sum_vec"]
                for tok, val in vec.items():
                    sum_vec[tok] = sum_vec.get(tok, 0.0) + val
                cluster["centroid"] = _l2_normalize_sparse(sum_vec)

        for cluster in clusters:
            grp = cluster["members"]
            all_groups.append(grp)
            if _is_multi_traj(grp):
                multi_traj_steps += len(grp)

    num_groups = len(all_groups)
    singleton_groups = sum(1 for g in all_groups if len(g) == 1)
    stats = {
        "memory/anchor_singleton_ratio": (singleton_groups / num_groups) if num_groups > 0 else 0.0,
        "memory/anchor_avg_group_size": (bsz / num_groups) if num_groups > 0 else 0.0,
        "memory/anchor_num_groups": float(num_groups),
        "memory/anchor_multi_traj_coverage": (multi_traj_steps / bsz) if bsz > 0 else 0.0,
    }
    return all_groups, stats
