"""Option A: Domain-agnostic On-Step Memory Branching with frozen 7B asymmetric negative-outlier judge."""
from __future__ import annotations

import difflib
import json
import random
import re
import urllib.request
from typing import Any

import numpy as np
import torch
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask

from verl.trainer.ppo.memory_credit import find_memory_split_token_idx, find_memory_token_span


MAX_MEMORY_CHARS = 1000
_MEMORY_BLOCK_RE = re.compile(r"<memory>(.*?)</memory>", re.IGNORECASE | re.DOTALL)
_LAST_ACTION_RE = re.compile(r"Action\s+\d+:\s*'([^\n]*)'\](?=\n|$)")
_OBS_SECTION_RE = re.compile(
    r"and your current observation is:\s*(.*?)\nYour admissible actions",
    re.DOTALL,
)


def compute_scheduled_lambda_mem(
    global_step: int,
    base_lambda: float,
    anneal_start_step: int = 0,
    anneal_end_step: int = 0,
    min_lambda: float = 0.0,
) -> float:
    """Compute linearly annealed `lambda_mem` at `global_step`."""
    if anneal_start_step <= 0 or anneal_end_step <= anneal_start_step:
        return float(base_lambda)
    if global_step <= anneal_start_step:
        return float(base_lambda)
    if global_step >= anneal_end_step:
        return float(min_lambda)
    frac = float(global_step - anneal_start_step) / float(anneal_end_step - anneal_start_step)
    return float(base_lambda) + frac * (float(min_lambda) - float(base_lambda))


def extract_mem_text(raw_response: str, max_chars: int = MAX_MEMORY_CHARS) -> str:
    """Return stripped (and environment-truncated) text inside `<memory>...</memory>`, or empty string."""
    if not raw_response:
        return ""
    m = _MEMORY_BLOCK_RE.search(raw_response)
    if m is None:
        return ""
    content = m.group(1).strip()
    if not content:
        return ""
    if max_chars > 0 and len(content) > max_chars:
        if max_chars <= 3:
            content = content[:max_chars]
        else:
            content = content[: max_chars - 3].rstrip() + "..."
    return content


def _get_copy_mask(batch: DataProto) -> np.ndarray | None:
    copy_arr = batch.non_tensor_batch.get("is_adjust_copy", None)
    if copy_arr is None:
        return None
    copy_np = np.asarray(copy_arr, dtype=bool)
    return copy_np if np.any(copy_np) else None


def parse_transition_from_prompt(
    prompt_text: str,
    anchor_obs: Any = "",
    prev_action: Any = "",
) -> tuple[str, str]:
    """Extract `(last_action, current_observation)` domain-agnostically from rollout metadata or prompt."""
    txt = str(prompt_text or "")
    meta_act = str(prev_action or "").strip()
    if meta_act:
        last_action = meta_act
    else:
        actions = _LAST_ACTION_RE.findall(txt)
        last_action = actions[-1].strip() if actions else ""

    m_obs = _OBS_SECTION_RE.search(txt)
    if m_obs is not None:
        obs = m_obs.group(1).strip()
    else:
        obs = str(anchor_obs or "").strip()
    return last_action, obs


def select_branch_step_indices(
    batch: DataProto,
    tokenizer: Any,
    max_branch_steps: int,
    size_divisor: int,
    seed: int = 0,
    stats_out: dict[str, float] | None = None,
) -> list[int]:
    """Select eligible transition step indices (`turn_idx >= 1`) rounded down to a multiple of `size_divisor`."""
    bsz = len(batch)
    if bsz == 0 or max_branch_steps <= 0 or size_divisor <= 0:
        if stats_out is not None:
            stats_out["mem_branch/eligible_history_dropped_count"] = 0.0
            stats_out["mem_branch/eligible_history_kept_count"] = 0.0
            stats_out["mem_branch/selected_history_dropped_count"] = 0.0
            stats_out["mem_branch/selected_history_kept_count"] = 0.0
        return []

    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )

    turn_idx_arr = batch.non_tensor_batch.get("turn_idx")
    prev_mem_arr = batch.non_tensor_batch.get("prev_memory")
    prompt_txt_arr = batch.non_tensor_batch.get("prompt_text")
    anchor_obs_arr = batch.non_tensor_batch.get("anchor_obs")
    prev_act_arr = batch.non_tensor_batch.get("prev_action")
    hist_drop_arr = batch.non_tensor_batch.get("history_dropped")
    if turn_idx_arr is None or prev_mem_arr is None or prompt_txt_arr is None:
        return []

    eligible: list[int] = []
    elig_dropped = 0
    elig_kept = 0
    copy_mask = _get_copy_mask(batch)
    for i in range(bsz):
        if copy_mask is not None and bool(copy_mask[i]):
            continue
        if int(turn_idx_arr[i]) < 1:
            continue
        if not str(prev_mem_arr[i] or "").strip():
            continue
        anc = anchor_obs_arr[i] if anchor_obs_arr is not None else ""
        pa = prev_act_arr[i] if prev_act_arr is not None else ""
        last_act, obs = parse_transition_from_prompt(str(prompt_txt_arr[i]), anc, prev_action=pa)
        if not last_act or not obs:
            continue

        valid_len = int(resp_mask[i].sum().item())
        if valid_len <= 0:
            continue
        resp_ids = responses[i, :valid_len].tolist()
        raw_resp = tokenizer.decode(resp_ids, skip_special_tokens=True)
        if not extract_mem_text(raw_resp):
            continue
        mem_span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
        if mem_span is None:
            continue
        eligible.append(i)
        if hist_drop_arr is not None and bool(hist_drop_arr[i]):
            elig_dropped += 1
        else:
            elig_kept += 1

    target = min(len(eligible), int(max_branch_steps))
    m_count = (target // int(size_divisor)) * int(size_divisor)
    if m_count <= 0:
        if stats_out is not None:
            stats_out["mem_branch/eligible_history_dropped_count"] = float(elig_dropped)
            stats_out["mem_branch/eligible_history_kept_count"] = float(elig_kept)
            stats_out["mem_branch/selected_history_dropped_count"] = 0.0
            stats_out["mem_branch/selected_history_kept_count"] = 0.0
        return []

    rng = random.Random(int(seed))
    chosen = sorted(rng.sample(eligible, m_count))
    if stats_out is not None:
        sel_dropped = sum(1 for i in chosen if hist_drop_arr is not None and bool(hist_drop_arr[i]))
        stats_out["mem_branch/eligible_history_dropped_count"] = float(elig_dropped)
        stats_out["mem_branch/eligible_history_kept_count"] = float(elig_kept)
        stats_out["mem_branch/selected_history_dropped_count"] = float(sel_dropped)
        stats_out["mem_branch/selected_history_kept_count"] = float(len(chosen) - sel_dropped)
    return chosen


def build_branch_gen_batch(
    batch: DataProto,
    sel_indices: list[int],
    num_extra: int,
    tokenizer: Any,
) -> DataProto:
    """Construct `(M * num_extra, L_prompt)` prompt batch for sampling extra on-step memory candidates."""
    idx_t = torch.tensor(sel_indices, dtype=torch.long)
    prompts = batch.batch["prompts"][idx_t]
    l_prompt = prompts.size(1)
    p_attn = batch.batch["attention_mask"][idx_t, :l_prompt]
    p_pos = batch.batch["position_ids"][idx_t, :l_prompt]

    prompts_rep = prompts.repeat_interleave(num_extra, dim=0)
    attn_rep = p_attn.repeat_interleave(num_extra, dim=0)
    pos_rep = p_pos.repeat_interleave(num_extra, dim=0)

    raw_prompt_ids = np.array(
        [prompts_rep[k][attn_rep[k].bool()].tolist() for k in range(prompts_rep.size(0))],
        dtype=object,
    )
    meta_info = {
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "recompute_log_prob": False,
        "do_sample": True,
    }
    return DataProto.from_dict(
        tensors={
            "input_ids": prompts_rep,
            "attention_mask": attn_rep,
            "position_ids": pos_rep,
        },
        non_tensors={"raw_prompt_ids": raw_prompt_ids},
        meta_info=meta_info,
    )


def score_candidates_via_server(
    judge_url: str,
    items: list[dict[str, str]],
    timeout: float = 180.0,
) -> tuple[list[float], float]:
    """Call local `judge7b_server.py` `/score` endpoint."""
    url = f"{judge_url.rstrip('/')}/score"
    payload = json.dumps({"items": items}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return [float(x) for x in body["scores"]], float(body.get("ms_per_cand", 0.0))


def compute_token_diff_mask(bot_ids: list[int], ref_ids: list[int]) -> list[bool]:
    """Return boolean mask over `bot_ids` marking tokens that differ from `ref_ids` (`SequenceMatcher`)."""
    sm = difflib.SequenceMatcher(None, ref_ids, bot_ids, autojunk=False)
    mask = [True] * len(bot_ids)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                mask[j] = False
    return mask


def select_diff_reference_and_mask(
    bot_j: int,
    scores: list[float],
    group_mem_ids: list[list[int] | None],
    margin_low_thr: float,
    diff_mask_mode: str = "nearest_better",
) -> tuple[list[bool] | None, int, float]:
    """Select reference candidate in group and return `(diff_mask, ref_j, seq_sim)` for `bot_j`."""
    bot_mem_ids = group_mem_ids[bot_j]
    if bot_mem_ids is None:
        return None, -1, 0.0
    if diff_mask_mode == "none":
        return [True] * len(bot_mem_ids), -1, 0.0
    if diff_mask_mode not in ("nearest_better", "top1"):
        raise ValueError(f"Unsupported diff_mask_mode: {diff_mask_mode}")

    bot_sc = scores[bot_j]
    other_valid = [j for j in range(len(scores)) if j != bot_j and group_mem_ids[j] is not None]
    better = [j for j in other_valid if scores[j] >= bot_sc + float(margin_low_thr)]
    if not better:
        better = [j for j in other_valid if scores[j] > bot_sc]
    if not better:
        return None, -1, 0.0

    if diff_mask_mode == "top1":
        ref_j = max(better, key=lambda j: scores[j])
        sim = difflib.SequenceMatcher(None, group_mem_ids[ref_j], bot_mem_ids, autojunk=False).ratio()
    else:
        best_key: tuple[float, float, int] | None = None
        ref_j = better[0]
        sim = 0.0
        for j in better:
            s_j = difflib.SequenceMatcher(None, group_mem_ids[j], bot_mem_ids, autojunk=False).ratio()
            key = (s_j, scores[j], -j)
            if best_key is None or key > best_key:
                best_key = key
                ref_j = j
                sim = s_j

    dmask = compute_token_diff_mask(bot_mem_ids, group_mem_ids[ref_j])
    return dmask, ref_j, float(sim)


def select_positive_reference_and_mask(
    bot_j: int,
    scores: list[float],
    group_mem_ids: list[list[int] | None],
    pos_min_score: float,
    pos_max_len_ratio: float,
    diff_min_tokens: int = 1,
) -> tuple[list[bool] | None, int, float, str]:
    """Filter candidate references by score, length, and non-empty positive diff tokens, then pick nearest."""
    bot_mem_ids = group_mem_ids[bot_j]
    if bot_mem_ids is None:
        return None, -1, 0.0, "no_bot"

    other_valid = [j for j in range(len(scores)) if j != bot_j and group_mem_ids[j] is not None]
    if not other_valid:
        return None, -1, 0.0, "no_ref"

    score_ok = [j for j in other_valid if scores[j] >= float(pos_min_score)]
    if not score_ok:
        return None, -1, 0.0, "low_score"

    max_allowed_len = int(round(len(bot_mem_ids) * float(pos_max_len_ratio))) + 4
    len_ok = [j for j in score_ok if len(group_mem_ids[j]) <= max_allowed_len]
    if not len_ok:
        return None, -1, 0.0, "too_long"

    min_toks = max(1, int(diff_min_tokens))
    diff_ok: list[tuple[int, list[bool]]] = []
    for j in len_ok:
        dmask_j = compute_token_diff_mask(group_mem_ids[j], bot_mem_ids)
        if sum(1 for flag in dmask_j if flag) >= min_toks:
            diff_ok.append((j, dmask_j))
    if not diff_ok:
        return None, -1, 0.0, "zero_diff"

    best_key: tuple[float, float, int] | None = None
    pos_ref_j, pos_dmask = diff_ok[0]
    pos_sim = 0.0
    for j, dmask_j in diff_ok:
        s_j = difflib.SequenceMatcher(None, group_mem_ids[j], bot_mem_ids, autojunk=False).ratio()
        key = (s_j, scores[j], -j)
        if best_key is None or key > best_key:
            best_key = key
            pos_ref_j = j
            pos_dmask = dmask_j
            pos_sim = s_j

    return pos_dmask, pos_ref_j, float(pos_sim), "ok"


def collect_branch_candidates(
    batch: DataProto,
    extra_out: DataProto,
    sel_indices: list[int],
    num_extra: int,
    tokenizer: Any,
) -> tuple[list[dict[str, str]], list[tuple[str, int]], list[str]]:
    """Extract `1 + num_extra` memory candidates and transition metadata per branched step."""
    main_responses = batch.batch["responses"]
    main_attn = batch.batch["attention_mask"]
    l_prompt = batch.batch["prompts"].size(1)

    extra_responses = extra_out.batch["responses"]
    extra_attn = extra_out.batch["attention_mask"]

    prev_mem_arr = batch.non_tensor_batch["prev_memory"]
    prompt_txt_arr = batch.non_tensor_batch["prompt_text"]
    anchor_obs_arr = batch.non_tensor_batch.get("anchor_obs")
    prev_act_arr = batch.non_tensor_batch.get("prev_action")

    judge_items: list[dict[str, str]] = []
    cand_refs: list[tuple[str, int]] = []  # ("main", idx) or ("extra", idx)
    cand_mems: list[str] = []

    for b, main_idx in enumerate(sel_indices):
        pm = str(prev_mem_arr[main_idx] or "").strip()
        anc = anchor_obs_arr[main_idx] if anchor_obs_arr is not None else ""
        pa = prev_act_arr[main_idx] if prev_act_arr is not None else ""
        last_act, obs = parse_transition_from_prompt(str(prompt_txt_arr[main_idx]), anc, prev_action=pa)

        # Candidate 0: main trajectory response
        m_valid_len = int(main_attn[main_idx, l_prompt:].sum().item())
        m_ids = main_responses[main_idx, :m_valid_len].tolist()
        m_text = extract_mem_text(tokenizer.decode(m_ids, skip_special_tokens=True)) or "(empty)"
        judge_items.append({"prev_mem": pm, "action": last_act, "obs": obs, "cand_mem": m_text})
        cand_refs.append(("main", main_idx))
        cand_mems.append(m_text)

        # Candidates 1..num_extra: extra generated responses
        for j in range(num_extra):
            ex_idx = b * num_extra + j
            e_valid_len = int(extra_attn[ex_idx, l_prompt:].sum().item())
            e_ids = extra_responses[ex_idx, :e_valid_len].tolist()
            e_text = extract_mem_text(tokenizer.decode(e_ids, skip_special_tokens=True)) or "(empty)"
            judge_items.append({"prev_mem": pm, "action": last_act, "obs": obs, "cand_mem": e_text})
            cand_refs.append(("extra", ex_idx))
            cand_mems.append(e_text)

    return judge_items, cand_refs, cand_mems


def build_autoencoder_eval_batch(
    judge_items: list[dict[str, str]],
    tokenizer: Any,
    max_prompt_len: int = 1024,
    max_resp_len: int = 768,
    pad_divisor: int = 1,
    decoupled_obs: bool = True,
) -> tuple[DataProto, list[tuple[int, int, bool, bool]], int]:
    """Build padded `(input_ids, attention_mask, position_ids, responses)` batch to score factorized autoencoder logprobs.

    When `decoupled_obs=True` (default), emits two independent rows per candidate (`2*N` rows):
      - even row `2*i`: reconstruct `prev_mem` given `cand_mem`
      - odd row `2*i + 1`: reconstruct `obs` given `(cand_mem, action)` WITHOUT feeding `prev_mem`
    """
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    pad_id = int(pad_id if pad_id is not None else 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", pad_id) or pad_id)

    def _encode_chat_prompt(user_content: str) -> list[int]:
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt_str = tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt_str = user_content + "\n"
        else:
            prompt_str = user_content + "\n"
        ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        return ids if ids else [eos_id]

    encoded_rows: list[tuple[list[int], list[int]]] = []
    spans: list[tuple[int, int, bool, bool]] = []
    for item in judge_items:
        cand_mem = str(item.get("cand_mem", "") or "").strip() or "(empty)"
        prev_mem = str(item.get("prev_mem", "") or "").strip()
        action = str(item.get("action", "") or "").strip()
        obs = str(item.get("obs", "") or "").strip()

        if decoupled_obs:
            p_prev = _encode_chat_prompt(
                "Given the updated working memory below, reconstruct the previous working memory.\n\n"
                f"Updated working memory:\n{cand_mem}"
            )
            prev_ids = list(tokenizer.encode(f"Previous memory:\n{prev_mem}", add_special_tokens=False))[:max_resp_len]
            if not prev_ids:
                prev_ids = [eos_id]

            p_obs = _encode_chat_prompt(
                "Given the updated working memory and the action taken, reconstruct the resulting environment observation.\n\n"
                f"Updated working memory:\n{cand_mem}\nAction taken: {action}"
            )
            obs_ids = list(tokenizer.encode(f"Observation: {obs}", add_special_tokens=False))[: min(256, max_resp_len)]
            if not obs_ids:
                obs_ids = [eos_id]

            encoded_rows.append((p_prev, prev_ids))
            encoded_rows.append((p_obs, obs_ids))
            spans.append((len(prev_ids), len(obs_ids), cand_mem == "(empty)", True))
        else:
            p_ids = _encode_chat_prompt(
                "Given the updated working memory below, reconstruct the previous working memory, "
                "the action just taken, and the resulting environment observation.\n\n"
                f"Updated working memory:\n{cand_mem}"
            )
            prev_ids = list(tokenizer.encode(f"Previous memory:\n{prev_mem}\n", add_special_tokens=False))
            obs_ids = list(tokenizer.encode(f"Action: {action}\nObservation: {obs}", add_special_tokens=False))
            if len(prev_ids) + len(obs_ids) > max_resp_len:
                keep_obs = min(len(obs_ids), min(256, max_resp_len))
                obs_ids = obs_ids[:keep_obs]
                prev_ids = prev_ids[: max(0, max_resp_len - len(obs_ids))]
            r_ids = prev_ids + obs_ids
            if not r_ids:
                r_ids = [eos_id]
                obs_ids = [eos_id]
            encoded_rows.append((p_ids, r_ids))
            spans.append((len(prev_ids), len(obs_ids), cand_mem == "(empty)", False))

    l_p = max(len(p) for p, _ in encoded_rows)
    l_r = max(len(r) for _, r in encoded_rows)
    n_real = len(encoded_rows)

    prompts = torch.full((n_real, l_p), pad_id, dtype=torch.long)
    responses = torch.full((n_real, l_r), pad_id, dtype=torch.long)
    attn = torch.zeros((n_real, l_p + l_r), dtype=torch.long)
    for row_idx, (p_ids, r_ids) in enumerate(encoded_rows):
        lp = len(p_ids)
        lr = len(r_ids)
        prompts[row_idx, l_p - lp :] = torch.tensor(p_ids, dtype=torch.long)
        attn[row_idx, l_p - lp : l_p] = 1
        responses[row_idx, :lr] = torch.tensor(r_ids, dtype=torch.long)
        attn[row_idx, l_p : l_p + lr] = 1

    input_ids = torch.cat([prompts, responses], dim=1)
    n_pad = (pad_divisor - (n_real % pad_divisor)) % pad_divisor if pad_divisor > 1 else 0
    if n_pad > 0:
        prompts = torch.cat([prompts, prompts[:1].repeat(n_pad, 1)], dim=0)
        responses = torch.cat([responses, responses[:1].repeat(n_pad, 1)], dim=0)
        input_ids = torch.cat([input_ids, input_ids[:1].repeat(n_pad, 1)], dim=0)
        attn = torch.cat([attn, attn[:1].repeat(n_pad, 1)], dim=0)

    position_ids = compute_position_id_with_mask(attn)
    ae_batch = DataProto.from_dict(
        tensors={
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attn,
            "position_ids": position_ids,
        },
        meta_info={
            "temperature": 1.0,
            "global_token_num": torch.sum(attn, dim=-1).tolist(),
        },
    )
    return ae_batch, spans, n_pad


def compute_autoencoder_scores_from_logprobs(
    ref_log_prob: torch.Tensor,
    spans: list[tuple[int, int, bool] | tuple[int, int, bool, bool]],
    ae_prev_ceil: float | None = -0.3,
    ae_obs_weight: float = 1.0,
) -> list[float]:
    """Compute `min(mean_lp_prev, ae_prev_ceil) + ae_obs_weight * mean_lp_obs` per candidate."""
    scores: list[float] = []
    for i, sp in enumerate(spans):
        n_prev, n_obs, is_empty = sp[0], sp[1], sp[2]
        decoupled = bool(sp[3]) if len(sp) > 3 else False
        if is_empty:
            scores.append(-10.0)
            continue
        if decoupled:
            row_prev = 2 * i
            row_obs = 2 * i + 1
            lp_prev = float(ref_log_prob[row_prev, :n_prev].mean().item()) if n_prev > 0 else (
                float(ae_prev_ceil) if ae_prev_ceil is not None else 0.0
            )
            lp_obs = float(ref_log_prob[row_obs, :n_obs].mean().item()) if n_obs > 0 else 0.0
        else:
            lp_prev = float(ref_log_prob[i, :n_prev].mean().item()) if n_prev > 0 else (
                float(ae_prev_ceil) if ae_prev_ceil is not None else 0.0
            )
            lp_obs = float(ref_log_prob[i, n_prev : n_prev + n_obs].mean().item()) if n_obs > 0 else 0.0
        eff_prev = min(lp_prev, float(ae_prev_ceil)) if ae_prev_ceil is not None else lp_prev
        scores.append(float(eff_prev + float(ae_obs_weight) * lp_obs))
    return scores


def build_aux_batch_and_gates(
    batch: DataProto,
    extra_out: DataProto,
    sel_indices: list[int],
    num_extra: int,
    tokenizer: Any,
    judge_url: str,
    margin_low_thr: float = 3.0,
    min_spread: float = 4.0,
    lambda_mem: float = 0.5,
    temperature: float = 1.0,
    pad_divisor: int = 1,
    max_bot_score: float | None = 0.0,
    diff_mask_mode: str = "nearest_better",
    diff_min_tokens: int = 1,
    diff_bg_weight: float = 0.0,
    diff_bg_cap_ratio: float | None = 0.25,
    pos_pull_coef: float = 0.0,
    pos_min_score: float = 2.0,
    pos_max_len_ratio: float = 1.15,
    precomputed_scores: list[float] | None = None,
    precomputed_ms_per_cand: float = 0.0,
    precomputed_candidates: tuple[list[dict[str, str]], list[tuple[str, int]], list[str]] | None = None,
    all_identical_low_thr: float | None = None,
) -> tuple[DataProto | None, list[tuple[int, list[bool] | None]], dict[str, float]]:
    """Score `1 + num_extra` memory candidates per step and build memory-only negative-outlier aux batch."""
    m_steps = len(sel_indices)
    k_total = 1 + int(num_extra)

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

    if precomputed_candidates is not None:
        judge_items, cand_refs, cand_mems = precomputed_candidates
    else:
        judge_items, cand_refs, cand_mems = collect_branch_candidates(
            batch=batch,
            extra_out=extra_out,
            sel_indices=sel_indices,
            num_extra=num_extra,
            tokenizer=tokenizer,
        )

    if precomputed_scores is not None:
        if len(precomputed_scores) != len(cand_mems):
            raise ValueError(
                f"Expected {len(cand_mems)} precomputed scores, got {len(precomputed_scores)}"
            )
        scores = [float(s) for s in precomputed_scores]
        ms_per_cand = float(precomputed_ms_per_cand)
    else:
        scores, ms_per_cand = score_candidates_via_server(judge_url, judge_items)

    has_loss_mask = "loss_mask" in batch.batch.keys()
    resp_mask_dtype = (
        batch.batch["response_mask"].dtype
        if "response_mask" in batch.batch.keys()
        else main_attn.dtype
    )
    trig_prompts: list[torch.Tensor] = []
    trig_responses: list[torch.Tensor] = []
    trig_input_ids: list[torch.Tensor] = []
    trig_attn: list[torch.Tensor] = []
    trig_resp_mask: list[torch.Tensor] = []
    trig_advantages: list[torch.Tensor] = []
    trig_loss_mask: list[torch.Tensor] = []

    suppress_targets: list[tuple[int, list[bool] | None]] = []
    spreads: list[float] = []
    margin_lows: list[float] = []
    diff_ref_sims: list[float] = []
    n_triggered = 0
    n_neg_triggered = 0
    n_pos_only_triggered = 0
    n_all_identical = 0
    n_all_identical_low_score = 0
    n_skip_below_threshold = 0
    n_skip_thresh_met_no_mem_tag = 0
    n_skip_above_max_bot_score = 0
    n_skip_zero_diff = 0
    n_bot_missing_mem_tag = 0
    main_is_bot_triggered = 0
    aux_penalized_tokens = 0
    aux_neg_bg_tokens = 0
    aux_neg_diff_abs_adv_sum = 0.0
    aux_neg_bg_abs_adv_sum = 0.0
    n_pos_pulled = 0
    n_pos_skip_low_score = 0
    n_pos_skip_too_long = 0
    n_pos_skip_zero_diff = 0
    n_triggered_hist_dropped = 0
    n_triggered_hist_kept = 0
    aux_pos_pulled_tokens = 0
    aux_pos_abs_adv_sum = 0.0
    bg = max(0.0, min(1.0, float(diff_bg_weight)))
    hist_drop_arr = batch.non_tensor_batch.get("history_dropped")
    ident_low_thr = (
        float(all_identical_low_thr)
        if all_identical_low_thr is not None
        else (float(max_bot_score) if max_bot_score is not None else 0.0)
    )

    for b in range(m_steps):
        base = b * k_total
        sc = scores[base : base + k_total]
        grp_mems = cand_mems[base : base + k_total]
        if all(m != "(empty)" for m in grp_mems) and len(set(grp_mems)) == 1:
            n_all_identical += 1
            if max(sc) <= ident_low_thr:
                n_all_identical_low_score += 1

        sorted_sc = sorted(sc)
        spread = sorted_sc[-1] - sorted_sc[0]
        margin_low = sorted_sc[1] - sorted_sc[0]
        spreads.append(spread)
        margin_lows.append(margin_low)
        bot_j = min(range(k_total), key=lambda j: sc[j])
        bot_score = sc[bot_j]
        src, src_idx = cand_refs[base + bot_j]

        if src == "main":
            row_p = main_prompts[src_idx]
            row_r = main_responses[src_idx]
            row_in = main_input_ids[src_idx]
            row_at = main_attn[src_idx].clone()
        else:
            row_p = extra_prompts[src_idx]
            row_r = extra_responses[src_idx]
            row_in = extra_input_ids[src_idx]
            row_at = extra_attn[src_idx].clone()

        r_valid_len = int(row_at[l_prompt:].sum().item())
        r_ids = row_r[:r_valid_len].tolist() if r_valid_len > 0 else []
        bot_span = find_memory_token_span(r_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
        has_valid_mem = (bot_span is not None) and (cand_mems[base + bot_j] != "(empty)")
        if not has_valid_mem:
            n_bot_missing_mem_tag += 1

        thresh_met = (margin_low >= margin_low_thr) and (spread >= min_spread)
        if not thresh_met:
            n_skip_below_threshold += 1
            continue
        if not has_valid_mem:
            n_skip_thresh_met_no_mem_tag += 1
            continue
        if max_bot_score is not None and bot_score > float(max_bot_score):
            n_skip_above_max_bot_score += 1
            continue

        eff_start = max(0, min(int(bot_span[0]), l_resp))
        eff_end = max(eff_start, min(int(bot_span[1]), l_resp))
        eff_len = eff_end - eff_start
        if eff_len <= 0:
            n_skip_thresh_met_no_mem_tag += 1
            continue

        group_mem_ids: list[list[int] | None] = [None] * k_total
        cand_spans: list[tuple[int, int] | None] = [None] * k_total
        group_mem_ids[bot_j] = row_r[eff_start:eff_end].tolist()
        cand_spans[bot_j] = (eff_start, eff_end)
        if diff_mask_mode != "none" or float(pos_pull_coef) > 0.0:
            for j in range(k_total):
                if j == bot_j or cand_mems[base + j] == "(empty)":
                    continue
                c_src, c_idx = cand_refs[base + j]
                c_resp = main_responses[c_idx] if c_src == "main" else extra_responses[c_idx]
                c_attn = main_attn[c_idx] if c_src == "main" else extra_attn[c_idx]
                c_valid_len = int(c_attn[l_prompt:].sum().item())
                if c_valid_len <= 0:
                    continue
                c_ids = c_resp[:c_valid_len].tolist()
                c_span = find_memory_token_span(c_ids, tokenizer, max_content_chars=MAX_MEMORY_CHARS)
                if c_span is not None:
                    c_s = max(0, min(int(c_span[0]), l_resp))
                    c_e = max(c_s, min(int(c_span[1]), l_resp))
                    if c_e > c_s:
                        group_mem_ids[j] = c_resp[c_s:c_e].tolist()
                        cand_spans[j] = (c_s, c_e)

        dmask, _ref_j, ref_sim = select_diff_reference_and_mask(
            bot_j=bot_j,
            scores=sc,
            group_mem_ids=group_mem_ids,
            margin_low_thr=margin_low_thr,
            diff_mask_mode=diff_mask_mode,
        )
        n_pen_tok = sum(1 for flag in dmask[:eff_len] if flag) if dmask is not None else 0
        neg_emitted = False
        if dmask is not None and n_pen_tok >= max(1, int(diff_min_tokens)):
            n_bg_tok = max(0, eff_len - n_pen_tok)
            if bg > 0.0 and n_bg_tok > 0:
                if diff_bg_cap_ratio is not None and float(diff_bg_cap_ratio) >= 0.0:
                    eff_bg = min(bg, (float(diff_bg_cap_ratio) * float(n_pen_tok)) / float(n_bg_tok))
                else:
                    eff_bg = bg
            else:
                eff_bg = 0.0

            row_at[l_prompt + eff_end :] = 0
            neg_rmask = torch.zeros((l_resp,), dtype=resp_mask_dtype)
            neg_rmask[eff_start:eff_end] = 1
            adv_row = torch.zeros((l_resp,), dtype=torch.float32)
            for t_idx in range(eff_len):
                if dmask[t_idx]:
                    adv_row[eff_start + t_idx] = -float(lambda_mem)
                elif eff_bg > 0.0:
                    adv_row[eff_start + t_idx] = -float(lambda_mem) * eff_bg

            n_neg_triggered += 1
            aux_penalized_tokens += n_pen_tok
            aux_neg_diff_abs_adv_sum += float(n_pen_tok) * abs(float(lambda_mem))
            if eff_bg > 0.0:
                aux_neg_bg_tokens += n_bg_tok
                aux_neg_bg_abs_adv_sum += float(n_bg_tok) * abs(float(lambda_mem) * eff_bg)
            if diff_mask_mode != "none":
                diff_ref_sims.append(ref_sim)

            trig_prompts.append(row_p)
            trig_responses.append(row_r)
            trig_input_ids.append(row_in)
            trig_attn.append(row_at)
            trig_resp_mask.append(neg_rmask)
            trig_advantages.append(adv_row)
            if has_loss_mask:
                row_lm = row_at.clone()
                row_lm[l_prompt:] = neg_rmask.to(row_lm.dtype)
                trig_loss_mask.append(row_lm)

            if src == "main":
                dmask_copy = list(dmask[:eff_len]) if diff_mask_mode != "none" else None
                suppress_targets.append((src_idx, dmask_copy))
                main_is_bot_triggered += 1
            neg_emitted = True
        else:
            n_skip_zero_diff += 1

        pos_emitted = False
        if float(pos_pull_coef) > 0.0 and diff_mask_mode != "none":
            pos_dmask, pos_ref_j, _pos_sim, pos_status = select_positive_reference_and_mask(
                bot_j=bot_j,
                scores=sc,
                group_mem_ids=group_mem_ids,
                pos_min_score=pos_min_score,
                pos_max_len_ratio=pos_max_len_ratio,
                diff_min_tokens=diff_min_tokens,
            )
            if pos_status == "low_score":
                n_pos_skip_low_score += 1
            elif pos_status == "too_long":
                n_pos_skip_too_long += 1
            elif pos_status == "zero_diff":
                n_pos_skip_zero_diff += 1
            elif pos_status == "ok" and pos_dmask is not None and pos_ref_j >= 0:
                ref_span = cand_spans[pos_ref_j]
                if ref_span is not None:
                    ref_s, ref_e = ref_span
                    ref_len = ref_e - ref_s
                    n_pos_tok = sum(1 for flag in pos_dmask[:ref_len] if flag)
                    if n_pos_tok >= max(1, int(diff_min_tokens)):
                        ref_src, ref_src_idx = cand_refs[base + pos_ref_j]
                        if ref_src == "main":
                            ref_p = main_prompts[ref_src_idx]
                            ref_r = main_responses[ref_src_idx]
                            ref_in = main_input_ids[ref_src_idx]
                            ref_at = main_attn[ref_src_idx].clone()
                        else:
                            ref_p = extra_prompts[ref_src_idx]
                            ref_r = extra_responses[ref_src_idx]
                            ref_in = extra_input_ids[ref_src_idx]
                            ref_at = extra_attn[ref_src_idx].clone()
                        ref_at[l_prompt + ref_e :] = 0
                        pos_rmask = torch.zeros((l_resp,), dtype=resp_mask_dtype)
                        pos_rmask[ref_s:ref_e] = 1
                        pos_adv_row = torch.zeros((l_resp,), dtype=torch.float32)
                        for t_idx in range(ref_len):
                            if pos_dmask[t_idx]:
                                pos_adv_row[ref_s + t_idx] = float(lambda_mem) * float(pos_pull_coef)
                        trig_prompts.append(ref_p)
                        trig_responses.append(ref_r)
                        trig_input_ids.append(ref_in)
                        trig_attn.append(ref_at)
                        trig_resp_mask.append(pos_rmask)
                        trig_advantages.append(pos_adv_row)
                        if has_loss_mask:
                            ref_lm = ref_at.clone()
                            ref_lm[l_prompt:] = pos_rmask.to(ref_lm.dtype)
                            trig_loss_mask.append(ref_lm)
                        n_pos_pulled += 1
                        aux_pos_pulled_tokens += n_pos_tok
                        aux_pos_abs_adv_sum += float(n_pos_tok) * abs(float(lambda_mem) * float(pos_pull_coef))
                        pos_emitted = True

        if neg_emitted or pos_emitted:
            n_triggered += 1
            if pos_emitted and not neg_emitted:
                n_pos_only_triggered += 1
            main_row_b = sel_indices[b]
            if hist_drop_arr is not None and bool(hist_drop_arr[main_row_b]):
                n_triggered_hist_dropped += 1
            else:
                n_triggered_hist_kept += 1

    aux_triggered_tokens = int(sum(int(rm.sum().item()) for rm in trig_resp_mask))
    mb_metrics = {
        "mem_branch/n_branched": float(m_steps),
        "mem_branch/n_triggered": float(n_triggered),
        "mem_branch/n_neg_triggered": float(n_neg_triggered),
        "mem_branch/n_pos_only_triggered": float(n_pos_only_triggered),
        "mem_branch/n_all_identical": float(n_all_identical),
        "mem_branch/n_all_identical_low_score": float(n_all_identical_low_score),
        "mem_branch/trigger_rate": float(n_triggered / max(1, m_steps)),
        "mem_branch/triggered_history_dropped_count": float(n_triggered_hist_dropped),
        "mem_branch/triggered_history_kept_count": float(n_triggered_hist_kept),
        "mem_branch/n_skip_below_threshold": float(n_skip_below_threshold),
        "mem_branch/n_skip_thresh_met_no_mem_tag": float(n_skip_thresh_met_no_mem_tag),
        "mem_branch/n_skip_above_max_bot_score": float(n_skip_above_max_bot_score),
        "mem_branch/n_skip_zero_diff": float(n_skip_zero_diff),
        "mem_branch/n_bot_missing_mem_tag": float(n_bot_missing_mem_tag),
        "mem_branch/main_is_bot_triggered": float(main_is_bot_triggered),
        "mem_branch/spread_mean": float(sum(spreads) / max(1, len(spreads))),
        "mem_branch/margin_low_mean": float(sum(margin_lows) / max(1, len(margin_lows))),
        "mem_branch/score_mean": float(sum(scores) / max(1, len(scores))),
        "mem_branch/judge_ms_per_cand": float(ms_per_cand),
        "mem_branch/aux_triggered_tokens": float(aux_triggered_tokens),
        "mem_branch/aux_penalized_tokens": float(aux_penalized_tokens),
        "mem_branch/aux_penalized_token_ratio": float(aux_penalized_tokens / max(1, aux_triggered_tokens)),
        "mem_branch/diff_ref_sim_mean": float(sum(diff_ref_sims) / max(1, len(diff_ref_sims))) if diff_ref_sims else 0.0,
        "mem_branch/diff_bg_weight": float(bg),
        "mem_branch/diff_bg_cap_ratio": (-1.0 if diff_bg_cap_ratio is None else float(diff_bg_cap_ratio)),
        "mem_branch/n_pos_pulled": float(n_pos_pulled),
        "mem_branch/n_pos_skip_low_score": float(n_pos_skip_low_score),
        "mem_branch/n_pos_skip_too_long": float(n_pos_skip_too_long),
        "mem_branch/n_pos_skip_zero_diff": float(n_pos_skip_zero_diff),
        "mem_branch/aux_pos_pulled_tokens": float(aux_pos_pulled_tokens),
        "mem_branch/signal_aux_neg_diff_tokens": float(aux_penalized_tokens),
        "mem_branch/signal_aux_neg_diff_abs_adv_sum": float(aux_neg_diff_abs_adv_sum),
        "mem_branch/signal_aux_neg_bg_tokens": float(aux_neg_bg_tokens),
        "mem_branch/signal_aux_neg_bg_abs_adv_sum": float(aux_neg_bg_abs_adv_sum),
        "mem_branch/signal_aux_pos_tokens": float(aux_pos_pulled_tokens),
        "mem_branch/signal_aux_pos_abs_adv_sum": float(aux_pos_abs_adv_sum),
    }

    n_aux_real = len(trig_prompts)
    if n_aux_real == 0:
        mb_metrics["mem_branch/aux_rows_in_actor"] = 0.0
        mb_metrics["mem_branch/aux_pad_rows"] = 0.0
        return None, suppress_targets, mb_metrics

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
        # Keep prompt mask valid for remove_padding/flash_attn_varlen while zeroing all response tokens.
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

    mb_metrics["mem_branch/aux_rows_in_actor"] = float(aux_prompts.size(0))
    mb_metrics["mem_branch/aux_pad_rows"] = float(n_pad)

    aux_batch = DataProto.from_dict(
        tensors=aux_tensors,
        meta_info={
            "temperature": float(temperature),
            "global_token_num": torch.sum(aux_attn, dim=-1).tolist(),
        },
    )
    return aux_batch, suppress_targets, mb_metrics


def apply_slca_memory_scaling(
    batch: DataProto,
    tokenizer: Any,
    mem_adv_scale: float = 1.0,
    stats_out: dict[str, float] | None = None,
) -> int:
    """Symmetrically scale main-trajectory advantages on `<memory>` tokens while preserving `<think>/<action>`."""
    scale = max(0.0, min(1.0, float(mem_adv_scale)))
    if scale >= 1.0:
        if stats_out is not None:
            stats_out["mem_branch/slca_scaled_rows"] = 0.0
            stats_out["mem_branch/slca_scaled_tokens"] = 0.0
            stats_out["mem_branch/slca_mem_adv_scale"] = 1.0
        return 0
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )
    scaled_rows = 0
    scaled_tokens = 0
    copy_mask = _get_copy_mask(batch)
    for idx in range(len(batch)):
        if copy_mask is not None and bool(copy_mask[idx]):
            continue
        valid_len = int(resp_mask[idx].sum().item())
        if valid_len <= 0:
            continue
        resp_ids = responses[idx, :valid_len].tolist()
        span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=0)
        if span is not None:
            s_idx = max(0, min(int(span[0]), l_resp))
            e_idx = max(s_idx, min(int(span[1]), l_resp))
            if e_idx > s_idx:
                advantages[idx, s_idx:e_idx] = advantages[idx, s_idx:e_idx] * scale
                scaled_rows += 1
                scaled_tokens += e_idx - s_idx
    if stats_out is not None:
        stats_out["mem_branch/slca_scaled_rows"] = float(scaled_rows)
        stats_out["mem_branch/slca_scaled_tokens"] = float(scaled_tokens)
        stats_out["mem_branch/slca_mem_adv_scale"] = float(scale)
    return scaled_rows


def apply_verbatim_memory_exclusion(
    batch: DataProto,
    tokenizer: Any,
    stats_out: dict[str, float] | None = None,
    mode: str = "pos_only",
) -> int:
    """Zero advantages on `<memory>` tokens when `<memory>` is an exact verbatim copy of `prev_memory`.

    mode='pos_only' (default): zero ONLY positive advantages (stops free-riding while preserving negative blame).
    mode='all': zero both positive and negative advantages on verbatim-copied `<memory>`.
    """
    if mode not in ("pos_only", "all"):
        raise ValueError(f"Unsupported verbatim memory exclusion mode: {mode!r}")

    prev_memory = batch.non_tensor_batch.get("prev_memory", None)
    if prev_memory is None:
        if stats_out is not None:
            stats_out["memory/verbatim_mem_copy_frac"] = 0.0
            stats_out["memory/verbatim_mem_pos_rows"] = 0.0
            stats_out["memory/verbatim_mem_neg_rows"] = 0.0
            stats_out["memory/verbatim_mem_zeroed_rows"] = 0.0
            stats_out["memory/verbatim_mem_zeroed_tokens"] = 0.0
            stats_out["memory/verbatim_mem_zero_mode_pos_only"] = float(mode == "pos_only")
        return 0

    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )

    eligible_rows = 0
    verbatim_rows = 0
    verbatim_pos_rows = 0
    verbatim_neg_rows = 0
    zeroed_rows = 0
    zeroed_tokens = 0
    copy_mask = _get_copy_mask(batch)
    for idx in range(len(batch)):
        if copy_mask is not None and bool(copy_mask[idx]):
            continue
        prev_str = str(prev_memory[idx] or "").strip()
        if not prev_str:
            continue
        eligible_rows += 1
        valid_len = int(resp_mask[idx].sum().item())
        if valid_len <= 0:
            continue
        resp_ids = responses[idx, :valid_len].tolist()
        resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
        cur_mem = extract_mem_text(resp_text)
        if not cur_mem:
            continue
        prev_norm = " ".join(prev_str.lower().split())
        cur_norm = " ".join(cur_mem.lower().split())
        if cur_norm != prev_norm:
            continue
        span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=0)
        if span is not None:
            s_idx = max(0, min(int(span[0]), l_resp))
            e_idx = max(s_idx, min(int(span[1]), l_resp))
            m_len = e_idx - s_idx
            if m_len > 0:
                mem_adv = advantages[idx, s_idx:e_idx]
                verbatim_rows += 1
                pos_mask = mem_adv > 0
                neg_mask = mem_adv < 0
                if bool(pos_mask.any().item()):
                    verbatim_pos_rows += 1
                if bool(neg_mask.any().item()):
                    verbatim_neg_rows += 1
                if mode == "pos_only":
                    n_zero = int(pos_mask.sum().item())
                    if n_zero > 0:
                        mem_adv[pos_mask] = 0.0
                        zeroed_rows += 1
                        zeroed_tokens += n_zero
                else:
                    mem_adv[:] = 0.0
                    zeroed_rows += 1
                    zeroed_tokens += m_len

    if stats_out is not None:
        stats_out["memory/verbatim_mem_copy_frac"] = (
            float(verbatim_rows / eligible_rows) if eligible_rows > 0 else 0.0
        )
        stats_out["memory/verbatim_mem_pos_rows"] = float(verbatim_pos_rows)
        stats_out["memory/verbatim_mem_neg_rows"] = float(verbatim_neg_rows)
        stats_out["memory/verbatim_mem_zeroed_rows"] = float(zeroed_rows)
        stats_out["memory/verbatim_mem_zeroed_tokens"] = float(zeroed_tokens)
        stats_out["memory/verbatim_mem_zero_mode_pos_only"] = float(mode == "pos_only")
    return zeroed_rows


def apply_main_freeride_suppression(
    batch: DataProto,
    suppress_main_targets: list[tuple[int, list[bool] | None]] | list[int],
    tokenizer: Any,
    stats_out: dict[str, float] | None = None,
    suppress_scale: float = 1.0,
) -> int:
    """Scale down positive main-trajectory advantages on flagged `<memory>` (or diff) tokens where main was Bot1 bad."""
    scale = max(0.0, min(1.0, float(suppress_scale)))
    if scale <= 0.0 or not suppress_main_targets:
        if stats_out is not None:
            stats_out["mem_branch/main_freeride_suppressed_tokens"] = 0.0
        return 0
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )
    suppressed = 0
    suppressed_tokens = 0
    copy_mask = _get_copy_mask(batch)
    for item in suppress_main_targets:
        if isinstance(item, tuple):
            idx, dmask = int(item[0]), item[1]
        else:
            idx, dmask = int(item), None
        if copy_mask is not None and bool(copy_mask[idx]):
            continue
        valid_len = int(resp_mask[idx].sum().item())
        if valid_len <= 0:
            continue
        resp_ids = responses[idx, :valid_len].tolist()
        max_chars = MAX_MEMORY_CHARS if dmask is not None else 0
        span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=max_chars)
        if span is None:
            continue
        s_idx = max(0, min(int(span[0]), l_resp))
        e_idx = max(s_idx, min(int(span[1]), l_resp))
        m_len = e_idx - s_idx
        if m_len <= 0:
            continue
        mem_adv = advantages[idx, s_idx:e_idx]
        if dmask is not None:
            bools = list(dmask[:m_len])
            if len(bools) < m_len:
                bools.extend([False] * (m_len - len(bools)))
            diff_t = torch.tensor(bools, dtype=torch.bool, device=mem_adv.device)
            zero_mask = (mem_adv > 0) & diff_t
        else:
            zero_mask = mem_adv > 0
        n_toks = int(zero_mask.sum().item())
        if n_toks > 0:
            mem_adv[zero_mask] = mem_adv[zero_mask] * (1.0 - scale)
            suppressed += 1
            suppressed_tokens += n_toks
    if stats_out is not None:
        stats_out["mem_branch/main_freeride_suppressed_tokens"] = float(suppressed_tokens)
    return suppressed


def compute_main_signal_breakdown(batch: DataProto, tokenizer: Any) -> dict[str, float]:
    """Compute token counts and sum(|advantage|) separately for main `<memory>` and `<think>/<action>` tokens."""
    responses = batch.batch["responses"]
    attention_mask = batch.batch["attention_mask"]
    advantages = batch.batch["advantages"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch
        else attention_mask[:, -l_resp:]
    )

    main_mem_tokens = 0
    main_mem_abs_adv_sum = 0.0
    main_act_tokens = 0
    main_act_abs_adv_sum = 0.0
    copy_mask = _get_copy_mask(batch)

    for idx in range(len(batch)):
        if copy_mask is not None and bool(copy_mask[idx]):
            continue
        row_mask = resp_mask[idx].bool()
        valid_len = int(row_mask.sum().item())
        if valid_len <= 0:
            continue
        resp_ids = responses[idx, :valid_len].tolist()
        span = find_memory_token_span(resp_ids, tokenizer, max_content_chars=0)
        abs_adv = advantages[idx].abs()
        if span is not None:
            s_idx = max(0, min(int(span[0]), l_resp))
            e_idx = max(s_idx, min(int(span[1]), l_resp))
            mem_mask = torch.zeros_like(row_mask)
            if e_idx > s_idx:
                mem_mask[s_idx:e_idx] = row_mask[s_idx:e_idx]
            act_mask = row_mask & (~mem_mask)
            main_mem_tokens += int(mem_mask.sum().item())
            main_mem_abs_adv_sum += float(abs_adv[mem_mask].sum().item())
            main_act_tokens += int(act_mask.sum().item())
            main_act_abs_adv_sum += float(abs_adv[act_mask].sum().item())
        else:
            main_act_tokens += int(row_mask.sum().item())
            main_act_abs_adv_sum += float(abs_adv[row_mask].sum().item())

    return {
        "mem_branch/signal_main_mem_tokens": float(main_mem_tokens),
        "mem_branch/signal_main_mem_abs_adv_sum": float(main_mem_abs_adv_sum),
        "mem_branch/signal_main_act_tokens": float(main_act_tokens),
        "mem_branch/signal_main_act_abs_adv_sum": float(main_act_abs_adv_sum),
    }


def interleave_main_and_aux_for_actor(main_batch: DataProto, aux_batch: DataProto | None) -> DataProto:
    """Evenly interleave `aux_batch` rows into `main_batch` keeping only `dp_actor.update_policy` keys."""
    req_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
    n_aux = 0 if aux_batch is None else len(aux_batch)
    if n_aux == 0:
        if "response_mask" in main_batch.batch.keys():
            req_keys.append("response_mask")
        if "ref_log_prob" in main_batch.batch.keys():
            req_keys.append("ref_log_prob")
        if "loss_mask" in main_batch.batch.keys():
            req_keys.append("loss_mask")
        tensors = {k: main_batch.batch[k] for k in req_keys}
        meta = {
            "temperature": main_batch.meta_info.get(
                "temperature", aux_batch.meta_info.get("temperature", 1.0) if aux_batch is not None else 1.0
            ),
            "multi_turn": main_batch.meta_info.get("multi_turn", False),
            "global_token_num": torch.sum(tensors["attention_mask"], dim=-1).tolist(),
        }
        return DataProto.from_dict(tensors=tensors, meta_info=meta)

    include_resp_mask = (
        "response_mask" in main_batch.batch.keys()
        or "response_mask" in aux_batch.batch.keys()
    )
    if include_resp_mask:
        req_keys.append("response_mask")
    if "ref_log_prob" in main_batch.batch.keys() and "ref_log_prob" in aux_batch.batch.keys():
        req_keys.append("ref_log_prob")
    if "loss_mask" in main_batch.batch.keys() and "loss_mask" in aux_batch.batch.keys():
        req_keys.append("loss_mask")

    n_main = len(main_batch)
    l_resp = main_batch.batch["responses"].size(1)

    total = n_main + n_aux
    # Spread n_aux rows evenly across the combined batch
    aux_slots = set(int((j + 0.5) * total / n_aux) for j in range(n_aux))
    while len(aux_slots) < n_aux:
        for pos in range(total):
            if pos not in aux_slots:
                aux_slots.add(pos)
                if len(aux_slots) == n_aux:
                    break

    merged: dict[str, torch.Tensor] = {}
    for k in req_keys:
        if k == "response_mask":
            t_main = (
                main_batch.batch["response_mask"].cpu()
                if "response_mask" in main_batch.batch.keys()
                else main_batch.batch["attention_mask"][:, -l_resp:].cpu()
            )
            t_aux = (
                aux_batch.batch["response_mask"].cpu()
                if "response_mask" in aux_batch.batch.keys()
                else aux_batch.batch["attention_mask"][:, -l_resp:].cpu()
            ).to(dtype=t_main.dtype)
        else:
            t_main = main_batch.batch[k].cpu()
            t_aux = aux_batch.batch[k].cpu().to(dtype=t_main.dtype)
        out = torch.empty((total, *t_main.shape[1:]), dtype=t_main.dtype)
        mi = 0
        ai = 0
        for pos in range(total):
            if pos in aux_slots:
                out[pos] = t_aux[ai]
                ai += 1
            else:
                out[pos] = t_main[mi]
                mi += 1
        assert mi == n_main and ai == n_aux
        merged[k] = out

    meta = {
        "temperature": main_batch.meta_info.get("temperature", aux_batch.meta_info.get("temperature", 1.0)),
        "multi_turn": main_batch.meta_info.get("multi_turn", False),
        "global_token_num": torch.sum(merged["attention_mask"], dim=-1).tolist(),
    }
    return DataProto.from_dict(tensors=merged, meta_info=meta)
