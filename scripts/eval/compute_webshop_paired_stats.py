#!/usr/bin/env python3
"""Rigorous Task-Level (N=500) & Target-ASIN Cluster-Level (G=128) Paired Statistical Evaluation for WebShop.

Replaces pooled 3x500=1500 McNemar tests (which treat repeated decoding seeds on the same task as independent)
with statistically valid hierarchical paired inference on the canonical WebShop split:
  1. Per-run (`greedy`, `t04_s0`, `t04_s1`, `t04_s2`) task-level exact two-sided McNemar test (`N=500` tasks).
  2. 3-seed `t=0.4` Task-Aggregated (`N=500` independent tasks):
     - Exact two-sided paired sign-flip `p`-value for `Delta SR` via exact integer dynamic programming
       (`count / 2^N_nz` over `3 * d_i in {-3..+3}`, zero Monte Carlo error and zero float underflow).
     - Two-sided paired sign-flip `p`-value for continuous `Delta Score` (`100,000` draws).
     - 95% paired task-level bootstrap confidence intervals (`20,000` resamples).
  3. 3-seed `t=0.4` Target-ASIN Cluster-Aggregated (`G=128` unique target ASINs):
     - Flips / resamples all tasks sharing a target ASIN together to account for product-level correlation.
     - Exact two-sided cluster sign-flip `p`-value for `Delta SR` via exact integer dynamic programming.
     - Two-sided cluster sign-flip `p`-value for `Delta Score` (`100,000` draws).
     - 95% cluster-bootstrap confidence intervals (`20,000` resamples, cluster-size weighted ratio estimator).

Split Protocol Note:
  Goal & Spec-Combination Disjoint Split (0/500 instruction overlap, 0/500 ASIN+options overlap with train/dev;
  Shared 1,000-Product Catalog across 128 Target ASINs).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_JSON = ROOT / "data/webshop/canonical_split_1k_seed0.json"


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    # Python int division produces IEEE-754 exact float without intermediate 0.5**n underflow
    p_one = num / (1 << n)
    return min(1.0, 2.0 * p_one)


def exact_integer_sign_flip_two_sided_p(int_diffs: list[int]) -> float:
    """Exact two-sided Rademacher sign-flip p-value P(|sum sigma_i |w_i|| >= |sum w_i|) via big-int 1D DP."""
    nz = [abs(int(w)) for w in int_diffs if int(w) != 0]
    obs = abs(sum(int(w) for w in int_diffs))
    if obs == 0 or not nz:
        return 1.0
    max_s = sum(nz)
    if obs > max_s:
        return 0.0
    # Track distribution of S = sum sigma_i a_i; since S has same parity as max_s, track exact counts by sum s.
    dist: dict[int, int] = {0: 1}
    for a in nz:
        nd: dict[int, int] = defaultdict(int)
        for s_val, cnt in dist.items():
            nd[s_val + a] += cnt
            nd[s_val - a] += cnt
        dist = nd
    tail_cnt = sum(cnt for s_val, cnt in dist.items() if abs(s_val) >= obs)
    total_cnt = 1 << len(nz)
    return min(1.0, tail_cnt / total_cnt)


def mc_sign_flip_two_sided_p(diffs: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Monte Carlo two-sided sign-flip p-value for continuous differences (with +1/+1 Phipson-Smyth correction)."""
    nz = diffs[np.abs(diffs) > 1e-12]
    obs = float(np.abs(np.sum(diffs)))
    if obs <= 1e-12 or nz.size == 0:
        return 1.0
    m = nz.size
    chunk = 10000
    ge = 0
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(b, m))
        sums = np.abs(signs @ nz)
        ge += int(np.sum(sums >= obs - 1e-12))
        done += b
    return float((ge + 1) / (n_perm + 1))


def task_bootstrap_ci(
    diffs_pp: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> tuple[float, float]:
    n = diffs_pp.size
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 2500
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        means[done : done + b] = np.mean(diffs_pp[idx], axis=1)
        done += b
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def cluster_bootstrap_ci(
    cluster_diff_sums_pp: np.ndarray,
    cluster_counts: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> tuple[float, float]:
    g = cluster_diff_sums_pp.size
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 5000
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, g, size=(b, g))
        num = np.sum(cluster_diff_sums_pp[idx], axis=1)
        den = np.sum(cluster_counts[idx], axis=1)
        means[done : done + b] = num / np.maximum(1.0, den)
        done += b
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def load_by_goal(path: Path) -> dict[int, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    return {int(r["goal_idx"]): r for r in raw}


def load_canonical_asin_map(split_json: Path) -> dict[int, str]:
    if not split_json.is_file():
        return {}
    payload = json.loads(split_json.read_text(encoding="utf-8"))
    goals = payload.get("goals", [])
    return {idx: str(g.get("asin", "")).upper() for idx, g in enumerate(goals)}


def evaluate_pair(
    pair_title: str,
    base_name: str,
    base_dir: Path,
    cand_name: str,
    cand_dir: Path,
    split_prefix: str,
    asin_by_goal: dict[int, str],
    n_boot: int,
    n_perm_score: int,
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    specs = ["greedy", "t04_s0", "t04_s1", "t04_s2"]
    t04_specs = ["t04_s0", "t04_s1", "t04_s2"]
    rng = np.random.default_rng(seed)

    per_run: dict[str, Any] = {}
    b_maps: dict[str, dict[int, dict[str, Any]]] = {}
    c_maps: dict[str, dict[int, dict[str, Any]]] = {}
    goal_ids: list[int] | None = None

    for sp in specs:
        bp = base_dir / f"{split_prefix}_{sp}" / "cases.json"
        cp = cand_dir / f"{split_prefix}_{sp}" / "cases.json"
        if not bp.is_file():
            raise FileNotFoundError(f"Missing baseline cases.json: {bp}")
        if not cp.is_file():
            raise FileNotFoundError(f"Missing candidate cases.json: {cp}")
        bmap = load_by_goal(bp)
        cmap = load_by_goal(cp)
        ids = sorted(bmap.keys())
        if ids != sorted(cmap.keys()):
            raise ValueError(f"Mismatched goal_idx set for {sp} between {bp} and {cp}")
        if goal_ids is None:
            goal_ids = ids
        elif ids != goal_ids:
            raise ValueError(f"Inconsistent goal_idx set across specs for {sp}")
        b_maps[sp] = bmap
        c_maps[sp] = cmap

        n = len(ids)
        bw = sum(1 for i in ids if bool(bmap[i]["won"]))
        cw = sum(1 for i in ids if bool(cmap[i]["won"]))
        bsr, csr = 100.0 * bw / n, 100.0 * cw / n
        bsc = 100.0 * sum(float(bmap[i]["score"]) for i in ids) / n
        csc = 100.0 * sum(float(cmap[i]["score"]) for i in ids) / n
        b_win = sum(1 for i in ids if bool(cmap[i]["won"]) and not bool(bmap[i]["won"]))
        c_win = sum(1 for i in ids if bool(bmap[i]["won"]) and not bool(cmap[i]["won"]))
        p_mc = exact_mcnemar_p(b_win, c_win)
        per_run[sp] = {
            "n_tasks": n,
            "base_won": bw,
            "cand_won": cw,
            "base_sr": round(bsr, 4),
            "cand_sr": round(csr, 4),
            "delta_sr_pp": round(csr - bsr, 4),
            "base_score": round(bsc, 4),
            "cand_score": round(csc, 4),
            "delta_score": round(csc - bsc, 4),
            "cand_only_wins": b_win,
            "base_only_wins": c_win,
            "exact_mcnemar_p": p_mc,
        }

    assert goal_ids is not None
    n_tasks = len(goal_ids)

    # 3-seed t=0.4 task-level aggregation (N=500)
    b_srs = [per_run[sp]["base_sr"] for sp in t04_specs]
    c_srs = [per_run[sp]["cand_sr"] for sp in t04_specs]
    b_scs = [per_run[sp]["base_score"] for sp in t04_specs]
    c_scs = [per_run[sp]["cand_score"] for sp in t04_specs]

    bsr_m, csr_m = float(np.mean(b_srs)), float(np.mean(c_srs))
    bsc_m, csc_m = float(np.mean(b_scs)), float(np.mean(c_scs))
    bsr_sd, csr_sd = float(np.std(b_srs, ddof=0)), float(np.std(c_srs, ddof=0))
    bsc_sd, csc_sd = float(np.std(b_scs, ddof=0)), float(np.std(c_scs, ddof=0))

    # Integer win difference per task across 3 seeds: k_i in {-3, -2, -1, 0, +1, +2, +3}
    task_int_sr_diffs: list[int] = []
    task_sr_diffs_pp = np.empty(n_tasks, dtype=np.float64)
    task_sc_diffs_pp = np.empty(n_tasks, dtype=np.float64)
    task_asins: list[str] = []

    for idx_pos, gid in enumerate(goal_ids):
        bw3 = sum(1 for sp in t04_specs if bool(b_maps[sp][gid]["won"]))
        cw3 = sum(1 for sp in t04_specs if bool(c_maps[sp][gid]["won"]))
        k_i = cw3 - bw3
        task_int_sr_diffs.append(k_i)
        task_sr_diffs_pp[idx_pos] = 100.0 * k_i / 3.0

        bs3 = sum(float(b_maps[sp][gid]["score"]) for sp in t04_specs) / 3.0
        cs3 = sum(float(c_maps[sp][gid]["score"]) for sp in t04_specs) / 3.0
        task_sc_diffs_pp[idx_pos] = 100.0 * (cs3 - bs3)

        rec_asin = str(c_maps["t04_s0"][gid].get("asin") or b_maps["t04_s0"][gid].get("asin") or "").upper()
        if not rec_asin:
            rec_asin = asin_by_goal.get(gid, f"GOAL_{gid}")
        task_asins.append(rec_asin)

    task_cand_net_wins = sum(1 for k in task_int_sr_diffs if k > 0)
    task_base_net_wins = sum(1 for k in task_int_sr_diffs if k < 0)
    task_ties = sum(1 for k in task_int_sr_diffs if k == 0)

    p_task_sr = exact_integer_sign_flip_two_sided_p(task_int_sr_diffs)
    p_task_sc = mc_sign_flip_two_sided_p(task_sc_diffs_pp, n_perm=n_perm_score, rng=rng)
    ci_task_sr = task_bootstrap_ci(task_sr_diffs_pp, n_boot=n_boot, rng=rng)
    ci_task_sc = task_bootstrap_ci(task_sc_diffs_pp, n_boot=n_boot, rng=rng)

    # Target-ASIN cluster-level aggregation (G=128 on test500)
    cluster_int_sr: dict[str, int] = defaultdict(int)
    cluster_sr_pp_sum: dict[str, float] = defaultdict(float)
    cluster_sc_pp_sum: dict[str, float] = defaultdict(float)
    cluster_n: dict[str, int] = defaultdict(int)

    for idx_pos, asin in enumerate(task_asins):
        cluster_int_sr[asin] += task_int_sr_diffs[idx_pos]
        cluster_sr_pp_sum[asin] += float(task_sr_diffs_pp[idx_pos])
        cluster_sc_pp_sum[asin] += float(task_sc_diffs_pp[idx_pos])
        cluster_n[asin] += 1

    asins_sorted = sorted(cluster_n.keys())
    g_clusters = len(asins_sorted)
    c_int_list = [cluster_int_sr[a] for a in asins_sorted]
    c_sr_sums = np.array([cluster_sr_pp_sum[a] for a in asins_sorted], dtype=np.float64)
    c_sc_sums = np.array([cluster_sc_pp_sum[a] for a in asins_sorted], dtype=np.float64)
    c_counts = np.array([cluster_n[a] for a in asins_sorted], dtype=np.float64)

    cluster_cand_wins = sum(1 for v in c_int_list if v > 0)
    cluster_base_wins = sum(1 for v in c_int_list if v < 0)
    cluster_ties = sum(1 for v in c_int_list if v == 0)

    p_cluster_sr = exact_integer_sign_flip_two_sided_p(c_int_list)
    p_cluster_sc = mc_sign_flip_two_sided_p(c_sc_sums, n_perm=n_perm_score, rng=rng)
    ci_cluster_sr = cluster_bootstrap_ci(c_sr_sums, c_counts, n_boot=n_boot, rng=rng)
    ci_cluster_sc = cluster_bootstrap_ci(c_sc_sums, c_counts, n_boot=n_boot, rng=rng)

    delta_sr_mean = csr_m - bsr_m
    delta_sc_mean = csc_m - bsc_m

    stats = {
        "title": pair_title,
        "base_name": base_name,
        "base_dir": str(base_dir),
        "cand_name": cand_name,
        "cand_dir": str(cand_dir),
        "n_tasks": n_tasks,
        "n_asin_clusters": g_clusters,
        "per_run_mcnemar": per_run,
        "t04_3seed_summary": {
            "base_sr_mean": round(bsr_m, 4),
            "base_sr_std_across_3seeds": round(bsr_sd, 4),
            "cand_sr_mean": round(csr_m, 4),
            "cand_sr_std_across_3seeds": round(csr_sd, 4),
            "delta_sr_pp": round(delta_sr_mean, 4),
            "base_score_mean": round(bsc_m, 4),
            "base_score_std_across_3seeds": round(bsc_sd, 4),
            "cand_score_mean": round(csc_m, 4),
            "cand_score_std_across_3seeds": round(csc_sd, 4),
            "delta_score": round(delta_sc_mean, 4),
        },
        "task_level_paired_t04": {
            "n_units": n_tasks,
            "cand_net_win_tasks": task_cand_net_wins,
            "base_net_win_tasks": task_base_net_wins,
            "tied_tasks": task_ties,
            "delta_sr_pp_95ci": [round(ci_task_sr[0], 4), round(ci_task_sr[1], 4)],
            "exact_sign_flip_p_sr": p_task_sr,
            "delta_score_95ci": [round(ci_task_sc[0], 4), round(ci_task_sc[1], 4)],
            "mc_sign_flip_p_score": p_task_sc,
        },
        "asin_cluster_paired_t04": {
            "n_clusters": g_clusters,
            "cand_net_win_clusters": cluster_cand_wins,
            "base_net_win_clusters": cluster_base_wins,
            "tied_clusters": cluster_ties,
            "delta_sr_pp_95ci": [round(ci_cluster_sr[0], 4), round(ci_cluster_sr[1], 4)],
            "exact_sign_flip_p_sr": p_cluster_sr,
            "delta_score_95ci": [round(ci_cluster_sc[0], 4), round(ci_cluster_sc[1], 4)],
            "mc_sign_flip_p_score": p_cluster_sc,
        },
    }

    lines = [
        f"## {pair_title}",
        "",
        "### A. Per-Decoding-Run Task-Level Results (`N=" + str(n_tasks) + "` independent tasks)",
        "",
        f"| Mode | {base_name} SR (`won/{n_tasks}`) | {base_name} Score | {cand_name} SR (`won/{n_tasks}`) | {cand_name} Score | ΔSR (`{cand_name}-{base_name}`, pp) | ΔScore | `{cand_name}` Wins / `{base_name}` Wins (`b/c`) | Task Exact McNemar `p` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in specs:
        r = per_run[sp]
        lines.append(
            f"| `{sp}` | {r['base_sr']:.2f}% ({r['base_won']}/{n_tasks}) | {r['base_score']:.2f} | "
            f"**{r['cand_sr']:.2f}%** ({r['cand_won']}/{n_tasks}) | **{r['cand_score']:.2f}** | "
            f"{r['delta_sr_pp']:+.2f} | {r['delta_score']:+.2f} | "
            f"{r['cand_only_wins']} / {r['base_only_wins']} | {r['exact_mcnemar_p']:.3g} |"
        )
    lines.append(
        f"| **`t=0.4` 3-seed mean ± std** | {bsr_m:.2f} ± {bsr_sd:.2f}% | {bsc_m:.2f} ± {bsc_sd:.2f} | "
        f"**{csr_m:.2f} ± {csr_sd:.2f}%** | **{csc_m:.2f} ± {csc_sd:.2f}** | "
        f"**{delta_sr_mean:+.2f}** | **{delta_sc_mean:+.2f}** | "
        f"{task_cand_net_wins} / {task_base_net_wins} (net tasks) | see Table B |"
    )
    lines.extend(
        [
            "",
            "### B. Rigorous Hierarchical Paired Inference on `t=0.4` (3-Seed Task Mean)",
            "",
            "| Aggregation Unit | Units (`N`) | Net Wins (`Cand / Base / Tie`) | ΔSR (pp) | 95% Paired Bootstrap CI (ΔSR) | Exact Two-Sided Sign-Flip `p` (ΔSR) | ΔScore | 95% Paired Bootstrap CI (ΔScore) | Two-Sided Sign-Flip `p` (ΔScore) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| **By Task** (`goal_idx` aggregated across 3 seeds) | {n_tasks} | {task_cand_net_wins} / {task_base_net_wins} / {task_ties} | "
            f"**{delta_sr_mean:+.2f} pp** | `[{ci_task_sr[0]:+.2f}, {ci_task_sr[1]:+.2f}]` | **`{p_task_sr:.3g}`** | "
            f"**{delta_sc_mean:+.2f}** | `[{ci_task_sc[0]:+.2f}, {ci_task_sc[1]:+.2f}]` | `{p_task_sc:.3g}` |",
            f"| **By Target ASIN Cluster** (shared-product cluster flip) | {g_clusters} | {cluster_cand_wins} / {cluster_base_wins} / {cluster_ties} | "
            f"**{delta_sr_mean:+.2f} pp** | `[{ci_cluster_sr[0]:+.2f}, {ci_cluster_sr[1]:+.2f}]` | **`{p_cluster_sr:.3g}`** | "
            f"**{delta_sc_mean:+.2f}** | `[{ci_cluster_sc[0]:+.2f}, {ci_cluster_sc[1]:+.2f}]` | `{p_cluster_sc:.3g}` |",
            "",
        ]
    )
    return stats, lines


def _parse_pair_spec(spec: str) -> tuple[str, str, Path, str, Path]:
    parts = spec.split("|")
    if len(parts) != 3:
        raise ValueError(f"Expected --pair 'TITLE|BASE=DIR|CAND=DIR', got: {spec!r}")
    title, b_part, c_part = parts
    if "=" not in b_part or "=" not in c_part:
        raise ValueError(f"Expected BASE=DIR and CAND=DIR in --pair, got: {spec!r}")
    b_name, b_dir = b_part.split("=", 1)
    c_name, c_dir = c_part.split("=", 1)
    return title.strip(), b_name.strip(), Path(b_dir.strip()), c_name.strip(), Path(c_dir.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--title",
        type=str,
        default="WebShop `test (500)` Paired Statistical Summary",
    )
    ap.add_argument(
        "--pair",
        action="append",
        required=True,
        help="Comparison spec: 'PAIR_TITLE|BASE_NAME=BASE_CASES_DIR|CAND_NAME=CAND_CASES_DIR'",
    )
    ap.add_argument("--split-prefix", type=str, default="test", choices=("test", "dev"))
    ap.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT_JSON)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--n-perm-score", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--skip-missing", action="store_true")
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    asin_by_goal = load_canonical_asin_map(args.split_json)
    md_lines = [
        f"# {args.title}",
        "",
        "- **Split Protocol**: Goal & Spec-Combination Disjoint Split (`0/500` identical instruction overlap, `0/500` `(ASIN, goal_options)` overlap with `train (6,206)` / `dev (200)`; Shared 1,000-Product Catalog across `128` Target ASINs on `test (500)`).",
        f"- **Statistical Protocol**: Aggregated across the 3 `t=0.4` decoding seeds per task (`N=500` tasks) and per target ASIN (`G=128` clusters) before testing — eliminating pooled `3x500=1,500` pseudo-replication. Exact two-sided Rademacher sign-flip `p`-values for `Delta SR` (big-int DP), `{args.n_perm_score:,}`-draw sign-flip `p`-values for continuous `Delta Score`, and `{args.n_boot:,}`-resample 95% paired/cluster bootstrap CIs (`seed={args.seed}`). Single-seed comparison caveat: reflects fixed training checkpoint variability across tasks/products; multi-training-seed mean ± std is reported separately.",
        "",
    ]

    all_pairs: list[dict[str, Any]] = []
    skipped_pairs: list[str] = []

    for p_idx, raw_spec in enumerate(args.pair):
        p_title, b_name, b_dir, c_name, c_dir = _parse_pair_spec(raw_spec)
        b_probe = b_dir / f"{args.split_prefix}_greedy" / "cases.json"
        c_probe = c_dir / f"{args.split_prefix}_greedy" / "cases.json"
        if args.skip_missing and (not b_probe.is_file() or not c_probe.is_file()):
            msg = f"Skipped `{p_title}` (missing `{b_probe}` or `{c_probe}`)"
            print(f"[WARN] {msg}", flush=True)
            skipped_pairs.append(msg)
            continue
        pair_stats, pair_md = evaluate_pair(
            pair_title=p_title,
            base_name=b_name,
            base_dir=b_dir,
            cand_name=c_name,
            cand_dir=c_dir,
            split_prefix=args.split_prefix,
            asin_by_goal=asin_by_goal,
            n_boot=args.n_boot,
            n_perm_score=args.n_perm_score,
            seed=args.seed + p_idx * 997,
        )
        all_pairs.append(pair_stats)
        md_lines.extend(pair_md)

    if skipped_pairs:
        md_lines.append("## Skipped Comparisons (Pending Peer Seed Run)")
        for sm in skipped_pairs:
            md_lines.append(f"- {sm}")
        md_lines.append("")

    payload = {
        "title": args.title,
        "split_protocol": "goal_and_spec_combination_disjoint_shared_1k_catalog",
        "split_prefix": args.split_prefix,
        "n_boot": args.n_boot,
        "n_perm_score": args.n_perm_score,
        "seed": args.seed,
        "pairs": all_pairs,
        "skipped": skipped_pairs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = "\n".join(md_lines)
    args.out_md.write_text(md_text + "\n", encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
