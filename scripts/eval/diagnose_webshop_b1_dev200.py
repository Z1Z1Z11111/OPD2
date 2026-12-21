#!/usr/bin/env python3
"""Single-JVM offline B1 diagnostic replay on WebShop `dev(200)` `cases.json` files.

Compares checkpoints via `--spec LABEL=PATH` (using `rsplit("=", 1)`) and reports:
- Official SR (`%`, `won/N`) & Avg Score (`×100`) — primary benchmark metric
- Fixed `.values()` Diagnostic SR (`%`, `won/N`) & Avg Score (`×100`) — supplementary diagnostic
- First-click Target ASIN Rate (`%`)
- Disqualified-Item Recovery Rate (`recovered_won / eps_entering_disq_item`, `%`, plus elim-switch eps/won)
- Switching (`>=2 ASINs`, `>=2 searches`, non-empty `Checked:`), buying disqualified items
- 3-opt SR / Score, timeouts, and repeat-selected option clicks
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import types
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (
    ROOT,
    ROOT / "rl/hiper",
    ROOT / "rl/hiper/agent_system/environments/env_package/webshop/webshop",
    ROOT / "outputs/small_exps",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from verl import DataProto  # noqa: F401
except ModuleNotFoundError:
    verl_stub = types.ModuleType("verl")
    verl_stub.__path__ = [str(ROOT / "rl/hiper/verl")]
    verl_stub.DataProto = object
    sys.modules["verl"] = verl_stub

try:
    import tensordict  # noqa: F401
except ModuleNotFoundError:
    td_stub = types.ModuleType("tensordict")
    td_stub.TensorDict = dict
    sys.modules["tensordict"] = td_stub

try:
    import omegaconf  # noqa: F401
except ModuleNotFoundError:
    oc_stub = types.ModuleType("omegaconf")
    oc_stub.OmegaConf = object
    sys.modules["omegaconf"] = oc_stub

import analyze_webshop_dev_errors as err_mod
from web_agent_site.envs import WebAgentTextEnv
from verl.trainer.ppo.webshop_credit import (
    _norm_ws,
    new_webshop_public_fact_store,
    parse_webshop_public_goal,
    update_webshop_public_facts,
)

_CONTROL_CLICKS = frozenset({
    "< prev",
    "back to search",
    "next >",
    "buy now",
    "description",
    "features",
    "reviews",
    "attributes",
    "search",
})
_ASIN_RE = re.compile(r"^b[a-z0-9]{9}$")


def _has_nonempty_checked(eff_mem: str) -> bool:
    for line in (eff_mem or "").splitlines():
        s = line.strip()
        if s.lower().startswith("checked:"):
            val = s.split(":", 1)[1].strip().lower()
            if val and val != "none":
                return True
    return False


def _evaluate_cases_file(server: Any, payload: dict, cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if isinstance(cases, dict) and "cases" in cases:
        cases = cases["cases"]
    n_ep = len(cases)
    assert n_ep > 0, f"Empty cases file: {cases_path}"

    max_score_err = 0.0
    orig_scores: list[float] = []
    orig_wins = 0
    fixed_scores: list[float] = []
    fixed_wins = 0

    first_click_target = 0
    eps_entered_disq = 0
    eps_disq_recovered_won = 0
    eps_disq_elim_sw = 0
    eps_disq_elim_sw_won = 0
    eps_ge2_asins = 0
    eps_ge2_asins_won = 0
    eps_ge2_searches = 0
    eps_nonempty_checked = 0
    eps_bought_disq = 0
    eps_timeout = 0

    n3_tot = 0
    n3_won = 0
    n3_scores: list[float] = []
    n3_to = 0
    n3_rep_clicks = 0

    for pos, c in enumerate(cases):
        gidx = int(c["goal_idx"])
        goal = payload["goals"][gidx]
        target_asin = str(goal["asin"]).strip().lower()
        n_gopts = len(goal.get("goal_options") or {})

        ep_env = WebAgentTextEnv(
            observation_mode="text",
            server=server,
            session_prefix=f"diag_p{pos}_",
            seed=0,
        )
        server.user_sessions.pop(ep_env.session, None)
        obs, _ = ep_env.reset(session=gidx)
        sid = ep_env.session

        m_ins = re.search(
            r"Instruction:\s*(?:\[SEP\]\s*)?(.*?)(?:\s*\[SEP\]\s*(?:Search|Back to Search)|$)",
            str(obs or ""),
            re.DOTALL,
        )
        task_desc = m_ins.group(1).strip() if (m_ins is not None and m_ins.group(1).strip()) else str(goal.get("instruction_text", ""))
        gspec = parse_webshop_public_goal(task_desc)
        ks = new_webshop_public_fact_store()
        update_webshop_public_facts(ks, obs, "", gspec, is_turn_zero=True)

        first_clicked_asin = ""
        clicked_asins: set[str] = set()
        entered_disq = False
        pending_disq_exit = ""
        did_disq_elim_sw = False
        bought_disq = False
        n_searches = 0
        saw_nonempty_chk = False
        rep_opt_clicks = 0
        final_reward = 0.0
        final_done = False

        for step_rec in c.get("trajectory", []):
            act_str = str(step_rec.get("action", "") or "")
            act_norm = _norm_ws(act_str)
            eff_mem = str(step_rec.get("effective_memory", "") or "")
            if _has_nonempty_checked(eff_mem):
                saw_nonempty_chk = True

            cur_asin_before = str(ks.get("current_asin", "") or "").lower()
            is_item_before = (ks.get("page_type") == "item") and bool(cur_asin_before)
            sel_vals_before = {_norm_ws(v) for v in (ks.get("selected_options") or {}).values() if _norm_ws(v)}
            inspected_before = set(ks.get("inspected_item_asins") or set())
            cur_disq_before = cur_asin_before in (ks.get("hard_disqualified_asins") or set())

            if act_norm.startswith("search["):
                n_searches += 1
            elif act_norm == "click[buy now]" and is_item_before and cur_disq_before:
                bought_disq = True

            m_cl = re.match(r"^click\[(.*)\]$", act_norm)
            cl_arg = _norm_ws(m_cl.group(1)) if m_cl else ""
            if is_item_before and cl_arg and (cl_arg not in _CONTROL_CLICKS) and (not _ASIN_RE.match(cl_arg)):
                if cl_arg in sel_vals_before:
                    rep_opt_clicks += 1

            next_obs, rew, done, _ = ep_env.step(act_str)
            next_avail = (
                ep_env.get_available_actions()
                if not done
                else {"has_search_bar": False, "clickables": []}
            )
            avail_str = " | ".join(
                (["search"] if next_avail.get("has_search_bar") else [])
                + [str(x) for x in next_avail.get("clickables", [])]
            )
            ev = update_webshop_public_facts(
                ks,
                obs_text=next_obs,
                executed_action=act_str,
                goal_spec=gspec,
                prompt_text=f"Your admissible actions of the current situation are: [{avail_str}].",
                is_turn_zero=False,
            )

            left_asin = str(ev.get("left_asin") or "").lower()
            if left_asin and left_asin in ks["hard_disqualified_asins"]:
                pending_disq_exit = left_asin

            entered = str(ev.get("entered_asin") or "").lower()
            if entered:
                if not first_clicked_asin:
                    first_clicked_asin = entered
                clicked_asins.add(entered)
                if entered in ks["hard_disqualified_asins"]:
                    entered_disq = True
                if pending_disq_exit and entered not in inspected_before and entered != pending_disq_exit:
                    did_disq_elim_sw = True
                    pending_disq_exit = ""

            obs = next_obs
            if done:
                final_reward = float(rew)
                final_done = True
                break

        if not final_done:
            eps_timeout += 1
        case_score = float(c["score"])
        err = abs(final_reward - case_score)
        if err > max_score_err:
            max_score_err = err

        won = abs(final_reward - 1.0) < 1e-6 if final_done else False
        orig_scores.append(final_reward)
        if won:
            orig_wins += 1

        sess = server.user_sessions.get(sid) or {}
        bought_asin = str(sess.get("asin") or "").upper() if final_done else ""
        fixed_sc = 0.0
        if final_done and bought_asin in server.product_item_dict:
            prod = server.product_item_dict[bought_asin]
            price = server.product_prices.get(bought_asin)
            fixed_sc, _ = err_mod._fixed_values_reward(prod, goal, price, sess.get("options") or {})
        fixed_scores.append(fixed_sc)
        if abs(fixed_sc - 1.0) < 1e-6:
            fixed_wins += 1

        server.user_sessions.pop(sid, None)

        if first_clicked_asin and first_clicked_asin == target_asin:
            first_click_target += 1
        if entered_disq:
            eps_entered_disq += 1
            if won:
                eps_disq_recovered_won += 1
        if did_disq_elim_sw:
            eps_disq_elim_sw += 1
            if won:
                eps_disq_elim_sw_won += 1
        if len(clicked_asins) >= 2:
            eps_ge2_asins += 1
            if won:
                eps_ge2_asins_won += 1
        if n_searches >= 2:
            eps_ge2_searches += 1
        if saw_nonempty_chk:
            eps_nonempty_checked += 1
        if bought_disq:
            eps_bought_disq += 1

        if n_gopts == 3:
            n3_tot += 1
            n3_scores.append(final_reward)
            if won:
                n3_won += 1
            if not final_done:
                n3_to += 1
            n3_rep_clicks += rep_opt_clicks

    assert max_score_err < 1e-3, f"Replay mismatch on {cases_path}: max_score_err={max_score_err}"
    return {
        "n_episodes": n_ep,
        "cases_path": str(cases_path),
        "replay_max_score_err": round(max_score_err, 6),
        "orig_won": orig_wins,
        "orig_sr_pct": round(100.0 * orig_wins / n_ep, 2),
        "orig_score_pct": round(100.0 * float(np.mean(orig_scores)), 2),
        "fixed_won": fixed_wins,
        "fixed_sr_pct": round(100.0 * fixed_wins / n_ep, 2),
        "fixed_score_pct": round(100.0 * float(np.mean(fixed_scores)), 2),
        "first_click_target": first_click_target,
        "first_click_target_pct": round(100.0 * first_click_target / n_ep, 2),
        "eps_entered_disq": eps_entered_disq,
        "eps_disq_recovered_won": eps_disq_recovered_won,
        "disq_recovery_pct": round(100.0 * eps_disq_recovered_won / max(1, eps_entered_disq), 2) if eps_entered_disq else 0.0,
        "eps_disq_elim_sw": eps_disq_elim_sw,
        "eps_disq_elim_sw_won": eps_disq_elim_sw_won,
        "eps_ge2_asins": eps_ge2_asins,
        "eps_ge2_asins_won": eps_ge2_asins_won,
        "eps_ge2_searches": eps_ge2_searches,
        "eps_nonempty_checked": eps_nonempty_checked,
        "eps_bought_disq": eps_bought_disq,
        "eps_timeout": eps_timeout,
        "n3_tot": n3_tot,
        "n3_won": n3_won,
        "n3_sr_pct": round(100.0 * n3_won / max(1, n3_tot), 2) if n3_tot else 0.0,
        "n3_score_pct": round(100.0 * float(np.mean(n3_scores)), 2) if n3_scores else 0.0,
        "n3_timeouts": n3_to,
        "n3_rep_clicks": n3_rep_clicks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", action="append", required=True, help="LABEL=PATH to dev_greedy/cases.json")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    specs: list[tuple[str, Path]] = []
    for raw in args.spec:
        label, path_str = raw.rsplit("=", 1)
        specs.append((label.strip(), Path(path_str.strip())))

    payload = json.loads(err_mod.SPLIT_PATH.read_text(encoding="utf-8"))
    env = WebAgentTextEnv(observation_mode="text", num_products=None, seed=0)
    err_mod._apply_canonical_split(env, payload)

    results: dict[str, dict[str, Any]] = {}
    for label, p in specs:
        results[label] = _evaluate_cases_file(env.server, payload, p)
    env.server.user_sessions.clear()

    labels = [l for l, _ in specs]
    rows = [
        ("Official SR (`%`, primary)", lambda d: f"**{d['orig_sr_pct']:.2f}%** ({d['orig_won']}/{d['n_episodes']})"),
        ("Official Avg Score (`×100`)", lambda d: f"**{d['orig_score_pct']:.2f}**"),
        ("Fixed `.values()` Diag SR (`%`)", lambda d: f"{d['fixed_sr_pct']:.2f}% ({d['fixed_won']}/{d['n_episodes']})"),
        ("Fixed `.values()` Diag Score", lambda d: f"{d['fixed_score_pct']:.2f}"),
        ("First-Click Target ASIN Rate", lambda d: f"**{d['first_click_target_pct']:.2f}%** ({d['first_click_target']}/{d['n_episodes']})"),
        ("Disq-Item Recovery Rate (won/hit)", lambda d: f"**{d['disq_recovery_pct']:.1f}%** ({d['eps_disq_recovered_won']}/{d['eps_entered_disq']})"),
        ("Disq-Elim Switch Eps (won)", lambda d: f"{d['eps_disq_elim_sw']} (won {d['eps_disq_elim_sw_won']})"),
        ("Episodes `>=2` ASINs (won)", lambda d: f"{d['eps_ge2_asins']} (won {d['eps_ge2_asins_won']})"),
        ("Episodes `>=2` searches", lambda d: f"{d['eps_ge2_searches']}"),
        ("Episodes non-empty `Checked:`", lambda d: f"{d['eps_nonempty_checked']}"),
        ("Episodes bought disqualified", lambda d: f"{d['eps_bought_disq']}"),
        ("Timeouts (all)", lambda d: f"{d['eps_timeout']}"),
        ("3-opt SR / Score", lambda d: f"{d['n3_sr_pct']:.1f}% ({d['n3_won']}/{d['n3_tot']}) / {d['n3_score_pct']:.2f}"),
        ("3-opt Timeouts / Rep Clicks", lambda d: f"{d['n3_timeouts']} / {d['n3_rep_clicks']}"),
        ("Replay Max Score Err", lambda d: f"{d['replay_max_score_err']}"),
    ]

    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join(["---:"] * len(labels)) + "|"
    md_lines = [
        "# WebShop 7B `B1` `dev(200)` Greedy Diagnostics",
        "",
        header,
        sep,
    ]
    for title, fn in rows:
        md_lines.append("| " + title + " | " + " | ".join(fn(results[l]) for l in labels) + " |")

    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
