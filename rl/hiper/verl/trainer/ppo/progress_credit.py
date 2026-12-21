"""Verifiable milestone-progress step-level credit (`A_progress`) for `<think>` + `<action>` tokens.

Complements `<memory>` fact-lifecycle credit (`fact_credit.py`) via strict 2-channel separation:
- `<memory>` tokens (`[0, e_idx)`) are 100% untouched (`progress_credit/mem_adv_max_diff == 0.0`).
- `<think>` + `<action>` tokens (`[e_idx, valid_len)`) receive group-normalized BEACON-style
  monotonic high-water-mark milestone progress credit computed from the same public observation
  fact store `K_t = F_e(a_{<t}, o_{<=t})` and immutable task goal `G`:
    * `Phi(K_t, G) in [0, 1]`: normalized goal-condition completion (`Simple`: 2 stages,
      `Clean/Heat/Cool`: 3 stages, `Look`: 2 stages, `Pick2`: 4 stages or 6 with transform).
    * Monotonic high-water mark `Phi_hwm`: propagates discounted positive credit
      `Delta Phi^+ * gamma^(t_k - s)` across valid search steps `[seg_start, t_k]` leading to a
      new milestone (`sum Delta Phi^+ <= 1.0`, strictly immune to drop/re-pick reward farming).
    * Immediate single-step regression penalty `Phi_{t+1} - Phi_t < 0` when an action undoes
      achieved progress (e.g., re-taking an already-delivered `Pick2` instance or dropping a
      target item onto a non-goal receptacle).
    * Within-`uid` group normalization with non-negative baseline floor `mu_g = max(0, mean(u))`
      so zero-progress / clutter steps never receive artificial positive credit.
"""
from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.fact_credit import (
    _norm_ws,
    _update_alfworld_public_facts,
    apply_fact_memory_credit,
    entity_matches_manip_target,
    extract_fixed_goal_text,
    parse_structured_goal,
    place_matches_goal_destination,
)
from verl.trainer.ppo.mem_branch import find_memory_token_span

_ACTION_TAG_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_TRANSFORM_APPLIANCE_PREFIX = {"clean": "sinkbasin", "hot": "microwave", "cool": "fridge"}


def _extract_decoded_action(resp_ids: list[int], tokenizer: Any) -> str:
    """Decode response tokens and return normalized `<action>...</action>` text, or empty string."""
    if not resp_ids:
        return ""
    text = tokenizer.decode(resp_ids, skip_special_tokens=True)
    m = _ACTION_TAG_RE.search(text or "")
    return _norm_ws(m.group(1)) if m else ""


def _new_fact_store() -> dict[str, Any]:
    return {
        "holding": "unknown",
        "obj_loc": {},
        "obj_states": {},
        "delivered_objs": set(),
        "inspected_locs": set(),
        "empty_for_goal_locs": set(),
        "uninspected_closed_locs": set(),
    }


def compute_goal_completion_potential(
    k_state: dict[str, Any],
    goal_spec: dict[str, Any],
    orig_goal_text: str,
    step_won: bool = False,
) -> float:
    """Compute normalized public-observation goal completion potential `Phi(K_t, G) in [0, 1]`."""
    if step_won:
        return 1.0
    if not orig_goal_text:
        return 0.0

    hold_cur = str(k_state.get("holding", "none") or "none")
    delivered: set[str] = k_state.get("delivered_objs", set())
    obj_loc: dict[str, str] = k_state.get("obj_loc", {})
    obj_states: dict[str, set[str]] = k_state.get("obj_states", {})

    is_look = bool(goal_spec.get("is_look", False))
    is_two = bool(goal_spec.get("is_two", False))
    req_tr = str(goal_spec.get("req_tr", "") or "")

    holding_target = (
        hold_cur not in ("", "none", "unknown")
        and entity_matches_manip_target(hold_cur, goal_spec, orig_goal_text)
    )

    if is_look:
        # 2 conditions: [hold manipulation target (NOT desklamp), examine under lamp (terminal win)]
        return 0.5 if holding_target else 0.0

    if is_two:
        # Both Pick2 items must be placed in the SAME specific receptacle instance (`Phi < 1.0` until `step_won`).
        loc_counts: dict[str, int] = defaultdict(int)
        for d_obj in delivered:
            d_loc = str(obj_loc.get(d_obj, "") or "")
            if d_loc and d_loc != "held":
                loc_counts[d_loc] += 1
        d_cnt = min(2, max(loc_counts.values()) if loc_counts else 0)
        holding_undelivered = holding_target and (hold_cur not in delivered)
        if not req_tr:
            stages = min(3, 2 * d_cnt + (1 if holding_undelivered else 0))
            return float(stages) / 4.0
        hold_tr = holding_undelivered and (req_tr in obj_states.get(hold_cur, set()))
        stages = min(5, 3 * d_cnt + (1 if holding_undelivered else 0) + (1 if hold_tr else 0))
        return float(stages) / 6.0

    if req_tr:
        # 3 conditions: [acquire target, transform target, deliver transformed target]; non-winning Phi < 1.0
        holding_transformed = bool(
            holding_target and hold_cur and (req_tr in obj_states.get(hold_cur, set()))
        )
        stages = (1 if holding_target else 0) + (1 if holding_transformed else 0)
        return float(stages) / 3.0

    # Simple pick-and-place: 2 conditions [acquire target, deliver target]; non-winning Phi < 1.0
    return 0.5 if holding_target else 0.0


def apply_progress_credit(
    batch: DataProto,
    tokenizer: Any,
    prog_cfg: dict[str, Any] | None = None,
    env_name: str = "",
    memory_schema: str = "v3_1",
) -> dict[str, float]:
    """Apply BEACON-style monotonic milestone progress credit exclusively to `<think>`+`<action>` tokens."""
    if "webshop" in str(env_name or "").lower() or str(memory_schema or "").lower() == "webshop_v3_1":
        from verl.trainer.ppo.webshop_credit import apply_webshop_progress_credit

        return apply_webshop_progress_credit(batch=batch, tokenizer=tokenizer, prog_cfg=prog_cfg)
    cfg = prog_cfg or {}
    lam = max(0.0, float(cfg.get("lambda_prog", 0.5)))
    gamma = float(cfg.get("gamma", 0.85))
    reg_weight = max(0.0, float(cfg.get("regression_weight", 1.0)))
    clip_norm = max(0.5, float(cfg.get("max_norm_credit", 2.0)))
    # Keep accepting `max_abs_adv` for config compatibility, but bound only the auxiliary increment
    # so `A' = A_GRPO + clip(lambda * norm_u, -c, c)` never clips/weakens large GRPO advantages.
    max_abs_aux = max(0.5, float(cfg.get("max_abs_aux", cfg.get("max_abs_adv", 3.0))))
    mask_empty_revisit_pos_prog = bool(cfg.get("mask_empty_revisit_pos_prog", False))
    explore_enable = bool(cfg.get("explore_enable", False))
    explore_lambda = max(0.0, float(cfg.get("explore_lambda", 0.10)))
    explore_max_novel_steps = max(0, int(cfg.get("explore_max_novel_steps", 10)))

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
    explore_bonus_by_row: dict[int, float] = {}

    n_rows_scanned = 0
    n_unclosed_mem_skipped = 0
    n_milestone_advances = 0
    n_regressions = 0
    n_discounted_search_steps = 0
    n_explore_zero_prog_trajs = 0

    for _, t_rows in traj_groups.items():
        t_rows.sort(key=lambda x: x[0])
        m = len(t_rows)
        if m == 0:
            continue

        first_pos, first_idx = t_rows[0]
        first_prompt = str(prompt_arr[first_idx] or "") if prompt_arr is not None else ""
        first_obs = str(obs_arr[first_idx] or "") if obs_arr is not None else ""
        orig_goal = extract_fixed_goal_text(first_prompt, first_obs)
        gspec = parse_structured_goal(orig_goal)

        k_state = _new_fact_store()
        _update_alfworld_public_facts(
            k_state,
            first_obs,
            orig_goal,
            goal_spec=gspec,
            is_turn_zero=(first_pos == 0),
        )
        phi_cur = compute_goal_completion_potential(k_state, gspec, orig_goal, step_won=False)
        phi_hwm = phi_cur
        seg_start = 0
        u_traj = [0.0] * m
        traj_novel_rows: list[int] = []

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
                    # Malformed/unclosed <memory>: snapshot full row and skip A_progress so pure GRPO is preserved.
                    n_unclosed_mem_skipped += 1
                    mem_before_list.append((r_idx, valid_len, advantages[r_idx, :valid_len].detach().clone()))

            step_won = False
            if rewards_arr is not None and rewards_arr[r_idx] is not None:
                step_won = float(rewards_arr[r_idx]) > 0.5
            elif k == m - 1 and ep_rewards_arr is not None and ep_rewards_arr[r_idx] is not None:
                step_won = float(ep_rewards_arr[r_idx]) > 0.5

            if k + 1 < m:
                next_r_idx = t_rows[k + 1][1]
                next_obs = str(obs_arr[next_r_idx] or "") if obs_arr is not None else ""
                if not orig_goal and prompt_arr is not None:
                    orig_goal = extract_fixed_goal_text(str(prompt_arr[next_r_idx] or ""), next_obs)
                    if orig_goal:
                        gspec = parse_structured_goal(orig_goal)

                # Snapshot pre-action public state strictly from K_t (never reads model <memory>).
                inspected_before = set(k_state["inspected_locs"])
                empty_before = set(k_state["empty_for_goal_locs"])
                uninsp_closed_before = set(k_state["uninspected_closed_locs"])
                hold_before = str(k_state.get("holding", "none") or "none")
                holding_target_before = (
                    hold_before not in ("", "none", "unknown")
                    and entity_matches_manip_target(hold_before, gspec, orig_goal)
                )
                target_seen_before = holding_target_before or any(
                    entity_matches_manip_target(oname, gspec, orig_goal)
                    for oname in k_state["obj_loc"].keys()
                )
                req_tr = str(gspec.get("req_tr", "") or "")
                holding_untransformed_target = (
                    holding_target_before
                    and bool(req_tr)
                    and (req_tr not in k_state["obj_states"].get(hold_before, set()))
                )
                obj_loc_before = dict(k_state["obj_loc"])

                _update_alfworld_public_facts(
                    k_state,
                    next_obs,
                    orig_goal,
                    goal_spec=gspec,
                    is_turn_zero=False,
                )

            phi_next = compute_goal_completion_potential(k_state, gspec, orig_goal, step_won=step_won)

            if k + 1 < m:
                newly_inspected = k_state["inspected_locs"] - inspected_before
                act_valid_k = True if valid_act_arr is None else bool(valid_act_arr[r_idx])
                act_no_eff_k = False if no_eff_arr is None else bool(no_eff_arr[r_idx])

                if valid_resp_ids and empty_before:
                    act_k = _extract_decoded_action(valid_resp_ids, tokenizer)
                    if act_k.startswith("go to "):
                        dest = _norm_ws(act_k[6:])
                        has_target_at_dest = any(
                            oloc == dest and entity_matches_manip_target(oname, gspec, orig_goal)
                            for oname, oloc in obj_loc_before.items()
                        )
                        is_purposeful_dest = holding_target_before and place_matches_goal_destination(dest, gspec)
                        app_prefix = _TRANSFORM_APPLIANCE_PREFIX.get(req_tr, "")
                        is_purposeful_appliance = (
                            holding_untransformed_target
                            and bool(app_prefix)
                            and (dest == app_prefix or dest.startswith(app_prefix + " "))
                        )
                        if (
                            (dest in empty_before)
                            and (dest not in uninsp_closed_before)
                            and (not has_target_at_dest)
                            and (not is_purposeful_dest)
                            and (not is_purposeful_appliance)
                            and (len(newly_inspected) == 0)
                            and (phi_next <= phi_cur + 1e-8)
                        ):
                            aimless_revisit_rows.add(r_idx)

                if (not target_seen_before) and act_valid_k and (not act_no_eff_k) and (len(newly_inspected) > 0):
                    traj_novel_rows.append(r_idx)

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

        for k, (_, r_idx) in enumerate(t_rows):
            raw_u_by_row[r_idx] = u_traj[k]
            g_uid = str(uid_arr[r_idx]) if uid_arr is not None else "global"
            uid_rows[g_uid].append(r_idx)

    n_pos_rows = 0
    n_neg_rows = 0
    n_decision_tokens = 0
    n_active_groups = 0
    n_revisit_pos_masked = 0
    n_explore_bonus_rows = 0
    grpo_dec_abs_sum = 0.0
    for r_idx, (d_start, d_end) in decision_spans.items():
        for tok_i in range(d_start, d_end):
            if float(resp_mask[r_idx, tok_i].item()) > 0.0:
                grpo_dec_abs_sum += abs(float(advantages[r_idx, tok_i].item()))
    aux_dec_abs_sum = 0.0
    explore_dec_abs_sum = 0.0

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
        "progress_credit/n_explore_zero_prog_trajs": float(n_explore_zero_prog_trajs),
        "progress_credit/n_explore_bonus_rows": float(n_explore_bonus_rows),
        "progress_credit/explore_dec_abs_sum": float(explore_dec_abs_sum),
    }


def apply_unsegmented_broadcast_credit(
    batch: DataProto,
    tokenizer: Any,
    fc_cfg: dict[str, Any] | None = None,
    prog_cfg: dict[str, Any] | None = None,
    memory_schema: str = "v3_1",
    env_name: str = "",
    aux_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Arm G ablation: compute identical Fact + Progress signals, then broadcast their sum uniformly.

    Preserves exact per-row total auxiliary signed budget (`sum_t delta_fact + sum_t delta_prog`)
    distributed evenly across all valid response tokens so Arm F vs Arm G isolates segmented
    memory/decision attribution from pure dense-reward addition.
    """
    orig_adv = batch.batch["advantages"].detach().clone()
    responses = batch.batch["responses"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch.keys()
        else batch.batch["attention_mask"][:, -l_resp:]
    )
    copy_arr = batch.non_tensor_batch.get("is_adjust_copy", None)

    delta_fact = torch.zeros_like(orig_adv)
    fc_metrics: dict[str, float] = {}
    fc_diag: dict[str, torch.Tensor] = {}
    if fc_cfg and bool(fc_cfg.get("enable", False)):
        batch.batch["advantages"].copy_(orig_adv)
        fc_metrics = apply_fact_memory_credit(
            batch=batch,
            tokenizer=tokenizer,
            fc_cfg=fc_cfg,
            memory_schema=memory_schema,
            env_name=env_name,
            diag_out=fc_diag,
        )
        delta_fact = (batch.batch["advantages"] - orig_adv).detach().clone()

    delta_prog = torch.zeros_like(orig_adv)
    pc_metrics: dict[str, float] = {}
    if prog_cfg and bool(prog_cfg.get("enable", False)):
        batch.batch["advantages"].copy_(orig_adv)
        pc_metrics = apply_progress_credit(
            batch=batch,
            tokenizer=tokenizer,
            prog_cfg=prog_cfg,
            env_name=env_name,
            memory_schema=memory_schema,
        )
        delta_prog = (batch.batch["advantages"] - orig_adv).detach().clone()

    if aux_out is not None:
        aux_out["delta_fact"] = delta_fact.detach().cpu().clone()
        aux_out["delta_prog"] = delta_prog.detach().cpu().clone()

    batch.batch["advantages"].copy_(orig_adv)

    fact_row_abs_sum = 0.0
    prog_row_abs_sum = 0.0
    mixed_row_abs_sum = 0.0
    fact_tok_abs_sum = 0.0
    prog_tok_abs_sum = 0.0
    n_both_active_rows = 0
    n_sign_conflict_rows = 0
    n_typeI_shield_only_conflict_rows = 0
    n_both_explicit_active_rows = 0
    n_typeII_explicit_conflict_rows = 0
    n_clip_rev_conflict_rows = 0
    budget_max_err = 0.0

    for i in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[i]):
            continue
        valid_i = resp_mask[i] > 0
        l_i = int(valid_i.sum().item())
        if l_i <= 0:
            continue

        s_fact = float(delta_fact[i, valid_i].sum().item())
        s_prog = float(delta_prog[i, valid_i].sum().item())
        s_exp = float(fc_diag["row_delta_explicit"][i].item()) if "row_delta_explicit" in fc_diag else s_fact
        s_prot = float(fc_diag["row_delta_prot"][i].item()) if "row_delta_prot" in fc_diag else 0.0
        s_uncap = float(fc_diag["row_delta_uncapped"][i].item()) if "row_delta_uncapped" in fc_diag else s_fact
        s_mix = s_fact + s_prog
        b_val = s_mix / float(l_i)
        batch.batch["advantages"][i, valid_i] = orig_adv[i, valid_i] + b_val

        fact_row_abs_sum += abs(s_fact)
        prog_row_abs_sum += abs(s_prog)
        mixed_row_abs_sum += abs(s_mix)
        fact_tok_abs_sum += float(delta_fact[i, valid_i].abs().sum().item())
        prog_tok_abs_sum += float(delta_prog[i, valid_i].abs().sum().item())
        if abs(s_exp) > 1e-8 and abs(s_prog) > 1e-8:
            n_both_explicit_active_rows += 1
            if (s_exp > 1e-8 and s_prog < -1e-8) or (s_exp < -1e-8 and s_prog > 1e-8):
                n_typeII_explicit_conflict_rows += 1
        if abs(s_fact) > 1e-8 and abs(s_prog) > 1e-8:
            n_both_active_rows += 1
            if (s_fact > 1e-8 and s_prog < -1e-8) or (s_fact < -1e-8 and s_prog > 1e-8):
                n_sign_conflict_rows += 1
                if abs(s_prot) > 1e-8 and abs(s_exp) <= 1e-8:
                    n_typeI_shield_only_conflict_rows += 1
                if not ((s_uncap > 1e-8 and s_prog < -1e-8) or (s_uncap < -1e-8 and s_prog > 1e-8)):
                    n_clip_rev_conflict_rows += 1

        row_err = abs(float((batch.batch["advantages"][i, valid_i] - orig_adv[i, valid_i]).sum().item()) - s_mix)
        if row_err > budget_max_err:
            budget_max_err = row_err

    assert budget_max_err < 1e-3, f"Unsegmented broadcast violated row budget conservation: err={budget_max_err}"
    denom = fact_row_abs_sum + prog_row_abs_sum
    cancel_ratio = (1.0 - mixed_row_abs_sum / denom) if denom > 1e-8 else 0.0

    out: dict[str, float] = {}
    out.update(fc_metrics)
    out.update(pc_metrics)
    out.update(
        {
            "unseg_broadcast/fact_row_abs_sum": float(fact_row_abs_sum),
            "unseg_broadcast/prog_row_abs_sum": float(prog_row_abs_sum),
            "unseg_broadcast/mixed_row_abs_sum": float(mixed_row_abs_sum),
            "unseg_broadcast/fact_tok_abs_sum": float(fact_tok_abs_sum),
            "unseg_broadcast/prog_tok_abs_sum": float(prog_tok_abs_sum),
            "unseg_broadcast/cancel_ratio": float(cancel_ratio),
            "unseg_broadcast/n_both_active_rows": float(n_both_active_rows),
            "unseg_broadcast/n_sign_conflict_rows": float(n_sign_conflict_rows),
            "unseg_broadcast/sign_conflict_row_frac": float(n_sign_conflict_rows / max(1, n_both_active_rows)),
            "unseg_broadcast/n_typeI_shield_only_conflict_rows": float(n_typeI_shield_only_conflict_rows),
            "unseg_broadcast/n_both_explicit_active_rows": float(n_both_explicit_active_rows),
            "unseg_broadcast/n_typeII_explicit_conflict_rows": float(n_typeII_explicit_conflict_rows),
            "unseg_broadcast/typeII_explicit_conflict_frac": float(
                n_typeII_explicit_conflict_rows / max(1, n_both_explicit_active_rows)
            ),
            "unseg_broadcast/n_clip_rev_conflict_rows": float(n_clip_rev_conflict_rows),
            "unseg_broadcast/budget_max_err": float(budget_max_err),
        }
    )
    return out


def apply_token_shuffled_credit(
    batch: DataProto,
    tokenizer: Any,
    fc_cfg: dict[str, Any] | None = None,
    prog_cfg: dict[str, Any] | None = None,
    memory_schema: str = "v3_1",
    env_name: str = "",
    shuffle_seed: int = 20261219,
    step_idx: int = 0,
    aux_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Arm H-RE ablation: compute identical segmented Fact + Progress auxiliary credits as F-RE,
    then uniformly permute the per-token auxiliary advantages across valid response tokens within each row.

    Strictly preserves:
    - GRPO outcome baseline `orig_adv` on every token (untouched);
    - Exact per-row auxiliary advantage multiset (positive/negative/zero token counts, signed sum,
      L1 norm with ZERO cross-channel cancellation, L2 norm, min/max, and full empirical distribution),
    isolating semantic token-position alignment (`<state>` vs `<think><action>`) from signal magnitude.
    """
    orig_adv = batch.batch["advantages"].detach().clone()
    responses = batch.batch["responses"]
    l_resp = responses.size(1)
    resp_mask = (
        batch.batch["response_mask"]
        if "response_mask" in batch.batch.keys()
        else batch.batch["attention_mask"][:, -l_resp:]
    )
    copy_arr = batch.non_tensor_batch.get("is_adjust_copy", None)

    delta_fact = torch.zeros_like(orig_adv)
    fc_metrics: dict[str, float] = {}
    fc_diag: dict[str, torch.Tensor] = {}
    if fc_cfg and bool(fc_cfg.get("enable", False)):
        batch.batch["advantages"].copy_(orig_adv)
        fc_metrics = apply_fact_memory_credit(
            batch=batch,
            tokenizer=tokenizer,
            fc_cfg=fc_cfg,
            memory_schema=memory_schema,
            env_name=env_name,
            diag_out=fc_diag,
        )
        delta_fact = (batch.batch["advantages"] - orig_adv).detach().clone()

    delta_prog = torch.zeros_like(orig_adv)
    pc_metrics: dict[str, float] = {}
    if prog_cfg and bool(prog_cfg.get("enable", False)):
        batch.batch["advantages"].copy_(orig_adv)
        pc_metrics = apply_progress_credit(
            batch=batch,
            tokenizer=tokenizer,
            prog_cfg=prog_cfg,
            env_name=env_name,
            memory_schema=memory_schema,
        )
        delta_prog = (batch.batch["advantages"] - orig_adv).detach().clone()

    if aux_out is not None:
        aux_out["delta_fact"] = delta_fact.detach().cpu().clone()
        aux_out["delta_prog"] = delta_prog.detach().cpu().clone()

    delta_seg = delta_fact + delta_prog
    batch.batch["advantages"].copy_(orig_adv)

    seg_l1_sum = 0.0
    shuf_l1_sum = 0.0
    multiset_max_err = 0.0
    n_active_rows = 0
    n_both_active_rows = 0
    n_sign_conflict_rows = 0
    n_typeI_shield_only_conflict_rows = 0
    n_both_explicit_active_rows = 0
    n_typeII_explicit_conflict_rows = 0
    n_clip_rev_conflict_rows = 0
    n_active_tokens = 0
    n_changed_tokens = 0

    base_seed = int(shuffle_seed) & 0x7FFFFFFF
    step_num = int(step_idx) & 0x7FFFFFFF

    for i in range(len(batch)):
        if copy_arr is not None and bool(copy_arr[i]):
            continue
        valid_mask_i = resp_mask[i] > 0
        valid_idx = torch.nonzero(valid_mask_i, as_tuple=False).squeeze(-1)
        l_i = int(valid_idx.numel())
        if l_i <= 0:
            continue

        s_fact = float(delta_fact[i, valid_idx].sum().item())
        s_prog = float(delta_prog[i, valid_idx].sum().item())
        s_exp = float(fc_diag["row_delta_explicit"][i].item()) if "row_delta_explicit" in fc_diag else s_fact
        s_prot = float(fc_diag["row_delta_prot"][i].item()) if "row_delta_prot" in fc_diag else 0.0
        s_uncap = float(fc_diag["row_delta_uncapped"][i].item()) if "row_delta_uncapped" in fc_diag else s_fact
        if abs(s_exp) > 1e-8 and abs(s_prog) > 1e-8:
            n_both_explicit_active_rows += 1
            if (s_exp > 1e-8 and s_prog < -1e-8) or (s_exp < -1e-8 and s_prog > 1e-8):
                n_typeII_explicit_conflict_rows += 1
        if abs(s_fact) > 1e-8 and abs(s_prog) > 1e-8:
            n_both_active_rows += 1
            if (s_fact > 1e-8 and s_prog < -1e-8) or (s_fact < -1e-8 and s_prog > 1e-8):
                n_sign_conflict_rows += 1
                if abs(s_prot) > 1e-8 and abs(s_exp) <= 1e-8:
                    n_typeI_shield_only_conflict_rows += 1
                if not ((s_uncap > 1e-8 and s_prog < -1e-8) or (s_uncap < -1e-8 and s_prog > 1e-8)):
                    n_clip_rev_conflict_rows += 1

        aux_vec = delta_seg[i, valid_idx]
        row_l1 = float(aux_vec.abs().sum().item())
        seg_l1_sum += row_l1
        if row_l1 <= 1e-12 or l_i <= 1:
            shuf_l1_sum += row_l1
            continue

        n_active_rows += 1
        tok_ids = responses[i, valid_idx].to(dtype=torch.int64)
        pos_w = torch.arange(1, l_i + 1, device=responses.device, dtype=torch.int64)
        tok_hash = int((tok_ids * pos_w).sum().item()) & 0x7FFFFFFF
        row_seed = (
            (base_seed * 6364136223846793005)
            ^ (step_num * 1442695040888963407)
            ^ ((i + 1) * 2685821657736338717)
            ^ tok_hash
        ) & 0x7FFFFFFFFFFFFFFF

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(row_seed))
        perm = torch.randperm(l_i, generator=gen).to(device=valid_idx.device)
        shuf_vec = aux_vec[perm]

        batch.batch["advantages"][i, valid_idx] = orig_adv[i, valid_idx] + shuf_vec
        shuf_l1_sum += float(shuf_vec.abs().sum().item())

        row_ms_err = float((torch.sort(shuf_vec).values - torch.sort(aux_vec).values).abs().max().item())
        if row_ms_err > multiset_max_err:
            multiset_max_err = row_ms_err

        n_active_tokens += l_i
        n_changed_tokens += int(((shuf_vec - aux_vec).abs() > 1e-8).sum().item())

    assert multiset_max_err < 1e-6, f"Token shuffle violated auxiliary multiset conservation: err={multiset_max_err}"
    assert abs(shuf_l1_sum - seg_l1_sum) < 1e-3, (
        f"Token shuffle L1 mismatch: shuf={shuf_l1_sum} vs seg={seg_l1_sum}"
    )

    out: dict[str, float] = {}
    out.update(fc_metrics)
    out.update(pc_metrics)
    out.update(
        {
            "token_shuffle/seg_l1_sum": float(seg_l1_sum),
            "token_shuffle/aux_l1_sum": float(shuf_l1_sum),
            "token_shuffle/multiset_max_err": float(multiset_max_err),
            "token_shuffle/n_active_rows": float(n_active_rows),
            "token_shuffle/n_both_active_rows": float(n_both_active_rows),
            "token_shuffle/n_sign_conflict_rows": float(n_sign_conflict_rows),
            "token_shuffle/sign_conflict_row_frac": float(n_sign_conflict_rows / max(1, n_both_active_rows)),
            "token_shuffle/n_typeI_shield_only_conflict_rows": float(n_typeI_shield_only_conflict_rows),
            "token_shuffle/n_both_explicit_active_rows": float(n_both_explicit_active_rows),
            "token_shuffle/n_typeII_explicit_conflict_rows": float(n_typeII_explicit_conflict_rows),
            "token_shuffle/typeII_explicit_conflict_frac": float(
                n_typeII_explicit_conflict_rows / max(1, n_both_explicit_active_rows)
            ),
            "token_shuffle/n_clip_rev_conflict_rows": float(n_clip_rev_conflict_rows),
            "token_shuffle/token_changed_frac": float(n_changed_tokens / max(1, n_active_tokens)),
        }
    )
    return out
