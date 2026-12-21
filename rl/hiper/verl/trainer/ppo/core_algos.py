# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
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
"""Core algorithm functions for GRPO training."""

from collections import defaultdict
import math

import numpy as np
import torch

import verl.utils.torch_functional as verl_F

from .memory_credit import cluster_memory_anchors, compute_discounted_step_returns


class AdaptiveKLController:
    """Adaptive KL controller described in https://arxiv.org/pdf/1909.08593.pdf."""

    def __init__(self, init_kl_coef, target_kl, horizon):
        self.value = init_kl_coef
        self.target = target_kl
        self.horizon = horizon

    def update(self, current_kl, n_steps):
        proportional_error = np.clip(current_kl / self.target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.value *= mult


class FixedKLController:
    """Fixed KL controller."""

    def __init__(self, kl_coef):
        self.value = kl_coef

    def update(self, current_kl, n_steps):
        pass


def get_kl_controller(kl_ctrl):
    if kl_ctrl.type == "fixed":
        return FixedKLController(kl_coef=kl_ctrl.kl_coef)
    if kl_ctrl.type == "adaptive":
        assert kl_ctrl.horizon > 0, f"horizon must be larger than 0. Got {kl_ctrl.horizon}"
        return AdaptiveKLController(init_kl_coef=kl_ctrl.kl_coef, target_kl=kl_ctrl.target_kl, horizon=kl_ctrl.horizon)
    raise NotImplementedError(f"Unsupported kl_ctrl.type: {kl_ctrl.type}")


def _aggregate_anchor_groups(
    groups: list[list[int]],
    step_targets: torch.Tensor,
    traj_ids: np.ndarray,
    min_unique_trajs: int,
    norm_by_std: bool,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute step-level anchor advantages with configurable group-size/std normalization."""
    adv = torch.zeros_like(step_targets)
    active = torch.zeros(step_targets.shape[0], dtype=torch.bool, device=step_targets.device)
    for member_indices in groups:
        if len(member_indices) < 2:
            continue
        if len({traj_ids[i] for i in member_indices}) < min_unique_trajs:
            continue
        grp = step_targets[member_indices]
        grp_mean = grp.mean()
        centered = grp - grp_mean
        if norm_by_std:
            grp_std = grp.std(unbiased=True)
            if float(grp_std.item()) <= epsilon:
                continue
            adv[member_indices] = torch.clamp(centered / (grp_std + epsilon), min=-3.0, max=3.0)
            active[member_indices] = True
        else:
            if float(torch.max(torch.abs(centered)).item()) <= epsilon:
                continue
            adv[member_indices] = centered
            active[member_indices] = True
    return adv, active


def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    compute_mean_std_cross_steps: bool = True,
    anchor_obs: np.ndarray | None = None,
    step_anchor_adv_coef: float = 0.0,
    step_anchor_mode: str = "obs",
    step_anchor_sim_threshold: float = 0.55,
    step_return_gamma: float = 0.0,
    step_anchor_norm_by_std: bool = True,
    step_anchor_min_unique_trajs: int = 2,
    step_anchor_hgpo_max_k: int = 3,
    step_anchor_hgpo_alpha: float = 3.0,
    efficiency_bonus_coef: float = 0.0,
    efficiency_bonus_temp: float = 0.1,
    is_adjust_copy: np.ndarray | None = None,
    adjust_src_id: np.ndarray | None = None,
    prev_memory: np.ndarray | None = None,
    turn_idx: np.ndarray | None = None,
    episode_rewards: np.ndarray | None = None,
    episode_lengths: np.ndarray | None = None,
    mem_token_mask: torch.Tensor | None = None,
    act_token_mask: torch.Tensor | None = None,
    mem_gates: torch.Tensor | None = None,
    metrics_out: dict[str, float] | None = None,
):
    """Compute group-relative outcome advantage for GRPO, with optional step-level anchor advantage and memory credit gating."""
    raw_scores = token_level_rewards.sum(dim=-1)
    bsz = raw_scores.shape[0]

    if is_adjust_copy is not None and np.any(is_adjust_copy):
        copy_mask_np = np.asarray(is_adjust_copy, dtype=bool)
        orig_indices = np.where(~copy_mask_np)[0]
    else:
        copy_mask_np = np.zeros(bsz, dtype=bool)
        orig_indices = np.arange(bsz, dtype=np.int64)

    if metrics_out is not None and is_adjust_copy is not None:
        metrics_out["memory/adjust_copy_rows"] = float(np.sum(copy_mask_np))

    n_orig = len(orig_indices)
    raw_orig = raw_scores[orig_indices].clone()
    index_orig = index[orig_indices]
    traj_orig = traj_index[orig_indices]
    ep_r_orig = np.array(episode_rewards[orig_indices], dtype=np.float64, copy=True) if episode_rewards is not None else None
    ep_l_orig = episode_lengths[orig_indices] if episode_lengths is not None else None
    anchor_orig = anchor_obs[orig_indices] if anchor_obs is not None else None
    prev_mem_orig = prev_memory[orig_indices] if prev_memory is not None else None
    turn_orig = turn_idx[orig_indices] if turn_idx is not None else None

    with torch.no_grad():
        # Optional SCOPE pairwise log-length efficiency reward on winning trajectories only
        if efficiency_bonus_coef > 0.0 and ep_r_orig is not None and ep_l_orig is not None:
            by_uid_traj: dict[object, dict[object, tuple[float, float, list[int]]]] = defaultdict(dict)
            for pos in range(n_orig):
                u = index_orig[pos]
                t = traj_orig[pos]
                if t not in by_uid_traj[u]:
                    by_uid_traj[u][t] = (float(ep_r_orig[pos]), float(ep_l_orig[pos]), [pos])
                else:
                    by_uid_traj[u][t][2].append(pos)
            win_bonuses: list[float] = []
            temp = max(1e-4, float(efficiency_bonus_temp))
            for tmap in by_uid_traj.values():
                win_trajs = [(info[1], info[2]) for info in tmap.values() if info[0] > 0.0 and info[1] > 0.0]
                if not win_trajs:
                    continue
                if len(win_trajs) == 1:
                    b_vals = [0.5]
                else:
                    lens = [max(1.0, wt[0]) for wt in win_trajs]
                    b_vals = []
                    for li in lens:
                        s = sum(
                            1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, math.log(lj / li) / temp))))
                            for lj in lens
                        )
                        b_vals.append(s / len(lens))
                for (_, rows), bi in zip(win_trajs, b_vals):
                    bonus = float(efficiency_bonus_coef) * 10.0 * float(bi)
                    win_bonuses.append(bonus)
                    for pos in rows:
                        raw_orig[pos] = raw_orig[pos] + bonus
                        ep_r_orig[pos] = ep_r_orig[pos] + bonus
            if metrics_out is not None:
                metrics_out["memory/efficiency_bonus_mean"] = (
                    float(sum(win_bonuses) / len(win_bonuses)) if win_bonuses else 0.0
                )

        scores_orig = raw_orig.clone()
        id2score = defaultdict(list)
        id2mean = {}
        id2std = {}
        seen_pairs = set()
        for i in range(n_orig):
            if (index_orig[i], traj_orig[i]) in seen_pairs:
                continue
            id2score[index_orig[i]].append(scores_orig[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index_orig[i], traj_orig[i]))
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0, device=scores_orig.device, dtype=scores_orig.dtype)
                id2std[idx] = torch.tensor(1.0, device=scores_orig.device, dtype=scores_orig.dtype)
            elif len(id2score[idx]) > 1:
                grp_t = torch.stack([v.detach() for v in id2score[idx]])
                id2mean[idx] = torch.mean(grp_t)
                id2std[idx] = torch.std(grp_t)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(n_orig):
            if norm_adv_by_std_in_grpo:
                scores_orig[i] = (scores_orig[i] - id2mean[index_orig[i]]) / (id2std[index_orig[i]] + epsilon)
            else:
                scores_orig[i] = scores_orig[i] - id2mean[index_orig[i]]

        if step_anchor_adv_coef > 0.0 and (anchor_orig is not None or (step_anchor_mode == "memory_semantic" and prev_mem_orig is not None)):
            if step_return_gamma > 0.0 and ep_r_orig is not None and ep_l_orig is not None and turn_orig is not None:
                step_targets = compute_discounted_step_returns(
                    raw_scores=raw_orig,
                    episode_rewards=ep_r_orig,
                    episode_lengths=ep_l_orig,
                    traj_uid=traj_orig,
                    turn_idx=turn_orig,
                    gamma=step_return_gamma,
                )
            else:
                step_targets = raw_orig

            if step_anchor_mode == "hgpo" and anchor_orig is not None and turn_orig is not None:
                by_traj_pos: dict[object, list[tuple[int, int]]] = defaultdict(list)
                for pos in range(n_orig):
                    by_traj_pos[traj_orig[pos]].append((int(turn_orig[pos]), pos))
                traj_obs_seq: dict[object, list[str]] = {}
                pos_in_traj: dict[int, int] = {}
                for t_id, items in by_traj_pos.items():
                    items.sort(key=lambda x: x[0])
                    traj_obs_seq[t_id] = [str(anchor_orig[p]) for _, p in items]
                    for idx_in_tr, (_, p) in enumerate(items):
                        pos_in_traj[p] = idx_in_tr

                max_k = max(1, int(step_anchor_hgpo_max_k))
                step_adv = torch.zeros_like(step_targets)
                weight_sum = torch.zeros_like(step_targets)
                for k in range(1, max_k + 1):
                    k_groups: dict[tuple[object, tuple[str, ...]], list[int]] = defaultdict(list)
                    for pos in range(n_orig):
                        p_tr = pos_in_traj[pos]
                        if p_tr + 1 < k:
                            continue
                        seq = traj_obs_seq[traj_orig[pos]]
                        key = (index_orig[pos], tuple(seq[p_tr - k + 1 : p_tr + 1]))
                        k_groups[key].append(pos)
                    adv_k, active_k = _aggregate_anchor_groups(
                        list(k_groups.values()),
                        step_targets=step_targets,
                        traj_ids=traj_orig,
                        min_unique_trajs=int(step_anchor_min_unique_trajs),
                        norm_by_std=bool(step_anchor_norm_by_std),
                        epsilon=epsilon,
                    )
                    w_k = math.exp(float(step_anchor_hgpo_alpha) * (k - 1))
                    mask_f = active_k.to(step_targets.dtype)
                    step_adv = step_adv + (w_k * mask_f) * adv_k
                    weight_sum = weight_sum + (w_k * mask_f)
                    if metrics_out is not None:
                        metrics_out[f"memory/anchor_hgpo_cov_k{k}"] = float(active_k.float().mean().item()) if n_orig > 0 else 0.0

                any_active = weight_sum > 0
                if any_active.any():
                    step_adv[any_active] = step_adv[any_active] / weight_sum[any_active]
                    if not step_anchor_norm_by_std:
                        g_std = step_adv[any_active].std(unbiased=False)
                        if float(g_std.item()) > epsilon:
                            step_adv[any_active] = step_adv[any_active] / (g_std + epsilon)
                step_adv = torch.clamp(step_adv, min=-3.0, max=3.0)
                if metrics_out is not None:
                    metrics_out["memory/anchor_multi_traj_coverage"] = (
                        float(any_active.float().mean().item()) if n_orig > 0 else 0.0
                    )
            else:
                if step_anchor_mode == "memory_semantic" and prev_mem_orig is not None:
                    groups, anchor_stats = cluster_memory_anchors(
                        uid=index_orig,
                        prev_memory=prev_mem_orig,
                        anchor_obs=anchor_orig,
                        turn_idx=turn_orig,
                        sim_threshold=step_anchor_sim_threshold,
                        traj_index=traj_orig,
                    )
                    if metrics_out is not None:
                        metrics_out.update(anchor_stats)
                else:
                    anchor_groups = defaultdict(list)
                    for i in range(n_orig):
                        anchor_groups[(index_orig[i], str(anchor_orig[i]))].append(i)
                    groups = list(anchor_groups.values())
                    if metrics_out is not None:
                        num_groups = len(groups)
                        singleton_groups = sum(1 for g in groups if len(g) == 1)
                        multi_traj_steps = sum(
                            len(g) for g in groups if len({traj_orig[i] for i in g}) >= int(step_anchor_min_unique_trajs) and len(g) >= 2
                        )
                        metrics_out.update(
                            {
                                "memory/anchor_singleton_ratio": (singleton_groups / num_groups) if num_groups > 0 else 0.0,
                                "memory/anchor_avg_group_size": (n_orig / num_groups) if num_groups > 0 else 0.0,
                                "memory/anchor_num_groups": float(num_groups),
                                "memory/anchor_multi_traj_coverage": (multi_traj_steps / n_orig) if n_orig > 0 else 0.0,
                            }
                        )

                step_adv, active = _aggregate_anchor_groups(
                    groups,
                    step_targets=step_targets,
                    traj_ids=traj_orig,
                    min_unique_trajs=int(step_anchor_min_unique_trajs),
                    norm_by_std=bool(step_anchor_norm_by_std),
                    epsilon=epsilon,
                )
                if not step_anchor_norm_by_std and active.any():
                    g_std = step_adv[active].std(unbiased=False)
                    if float(g_std.item()) > epsilon:
                        step_adv[active] = step_adv[active] / (g_std + epsilon)
                step_adv = torch.clamp(step_adv, min=-3.0, max=3.0)

            scores_orig = scores_orig + step_anchor_adv_coef * step_adv

        scores = torch.zeros_like(raw_scores)
        scores[orig_indices] = scores_orig
        # Copy rows added by adjust_batch keep zero advantage/return so they never alter updates.
        _ = adjust_src_id

        if mem_token_mask is not None and act_token_mask is not None and mem_gates is not None:
            m_mask = mem_token_mask.to(device=scores.device, dtype=scores.dtype)
            a_mask = act_token_mask.to(device=scores.device, dtype=scores.dtype)
            g_vals = mem_gates.to(device=scores.device, dtype=scores.dtype).unsqueeze(-1)
            token_weights = a_mask + g_vals * m_mask
            scores = scores.unsqueeze(-1) * token_weights * response_mask
        else:
            scores = scores.unsqueeze(-1) * response_mask

    return scores, scores.clone()


def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str):
    """Aggregate the token-level loss matrix into a scalar."""
    if loss_agg_mode == "token-mean":
        return verl_F.masked_mean(loss_mat, loss_mask)
    if loss_agg_mode == "seq-mean-token-sum":
        return torch.mean(torch.sum(loss_mat * loss_mask, dim=-1))
    if loss_agg_mode == "seq-mean-token-mean":
        return torch.mean(torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1))
    if loss_agg_mode == "seq-mean-token-sum-norm":
        return torch.sum(torch.sum(loss_mat * loss_mask, dim=-1)) / loss_mask.shape[-1]
    raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")


def compute_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """Compute the clipped PPO/GRPO policy objective."""
    assert clip_ratio_c > 1.0, f"clip_ratio_c must be > 1.0, got {clip_ratio_c}."

    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_policy_loss_gspo(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "seq-mean-token-mean",
):
    """Compute the clipped GSPO policy objective."""
    assert clip_ratio_c > 1.0, f"clip_ratio_c must be > 1.0, got {clip_ratio_c}."
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    negative_approx_kl = log_prob - old_log_prob
    seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths
    log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
    log_seq_importance_ratio = torch.clamp(log_seq_importance_ratio, max=10.0)
    seq_importance_ratio = torch.exp(log_seq_importance_ratio)

    pg_losses1 = -advantages * seq_importance_ratio
    pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - cliprange_low, 1 + cliprange_high)
    pg_losses = torch.maximum(pg_losses1, pg_losses2)

    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode="seq-mean-token-mean")
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)
    pg_clipfrac_lower = torch.tensor(0.0, device=pg_loss.device)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_entropy_loss(logits, response_mask, loss_agg_mode: str = "token-mean"):
    token_entropy = verl_F.entropy_from_logits(logits)
    return agg_loss(loss_mat=token_entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)


def kl_penalty(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty) -> torch.FloatTensor:
    """Compute KL divergence given logprob and ref_logprob."""
    if kl_penalty in ("kl", "k1"):
        return logprob - ref_logprob
    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()
    if kl_penalty in ("mse", "k2"):
        return 0.5 * (logprob - ref_logprob).square()
    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)
    raise NotImplementedError(f"Unsupported kl_penalty: {kl_penalty}")
