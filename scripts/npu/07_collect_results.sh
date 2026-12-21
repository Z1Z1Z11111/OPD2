#!/usr/bin/env bash
# Collect lightweight training metrics + eval summaries into results/<TAG>/ for easy GitHub push back.
# Strictly skips any file larger than 10MB and never copies checkpoints/weights.
# Usage:
#   bash scripts/npu/07_collect_results.sh <RUN_OUT_DIR> <RESULT_TAG>
# Example:
#   bash scripts/npu/07_collect_results.sh outputs/ws_v32_armF_RE_100_wsd50_from0_m128_s0_7b_npu ws_7b_fre_s100_s0
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

SRC_DIR="${1:?Usage: $0 <RUN_OUT_DIR> <RESULT_TAG>}"
TAG="${2:?Missing RESULT_TAG}"
DST_DIR="${REPO_ROOT}/results/${TAG}"
mkdir -p "${DST_DIR}"

"${PYTHON}" - "${SRC_DIR}" "${DST_DIR}" "${TAG}" <<'PY'
import json, re, shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
tag = sys.argv[3]
MAX_BYTES = 10 * 1024 * 1024  # 10 MB hard safety cap for GitHub sync

assert src.is_dir(), f"Source output dir not found: {src}"

# 1) Parse train_*.log into compact per-step curve JSON + Markdown
logs = sorted(src.glob("train_*.log"))
steps_data = []
val_points = []
for lf in logs:
    txt = lf.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        if "step:" not in line:
            continue
        m_st = re.search(r"step:(\d+)\b", line)
        if not m_st:
            continue
        st = int(m_st.group(1))
        rec = {"step": st}
        for key in (
            "episode/success_rate",
            "episode/length/mean",
            "actor/lr_1e6",
            "actor/pg_loss",
            "actor/kl_loss",
            "actor/grad_norm",
            "unseg_broadcast/sign_conflict_row_frac",
            "unseg_broadcast/cancel_ratio",
            "fact_credit/aux_to_grpo_abs_ratio",
            "progress_credit/aux_to_grpo_abs_ratio",
            "timing_s/step",
        ):
            m_k = re.search(re.escape(key) + r":([-0-9.eE+]+)", line)
            if m_k:
                rec[key] = float(m_k.group(1))
        if len(rec) > 1:
            steps_data.append(rec)
        # Capture validation lines
        m_val = re.search(r"val(?:-core)?/[^:]*success[^:]*:([-0-9.eE+]+)", line)
        if m_val:
            val_points.append({"step": st, "val_sr": float(m_val.group(1))})
    # Also save last 120 lines of log as compact tail
    tail_lines = txt.splitlines()[-120:]
    (dst / f"{lf.stem}_tail.txt").write_text("\n".join(tail_lines) + "\n", encoding="utf-8")

if steps_data or val_points:
    (dst / "train_curve.json").write_text(
        json.dumps({"tag": tag, "steps": steps_data, "val_points": val_points}, indent=2) + "\n",
        encoding="utf-8",
    )
    md = [f"# Training Curve Summary: `{tag}`", ""]
    if val_points:
        md.append("## Validation Checkpoints")
        md.append("| Step | Val SR |")
        md.append("|---:|---:|")
        for vp in val_points:
            md.append(f"| {vp['step']} | {100.0 * vp['val_sr']:.2f}% |")
        md.append("")
    if steps_data:
        md.append("## Train Steps (Sampled every 10 steps + last)")
        md.append("| Step | Train SR | Avg Len | LR (×1e-6) | Step Sec | Grad Norm |")
        md.append("|---:|---:|---:|---:|---:|---:|")
        for r in steps_data:
            if r["step"] in (1, 100) or r["step"] % 10 == 0 or r is steps_data[-1]:
                sr = f"{100.0*r['episode/success_rate']:.1f}%" if "episode/success_rate" in r else "—"
                ln = f"{r['episode/length/mean']:.1f}" if "episode/length/mean" in r else "—"
                lr = f"{r['actor/lr_1e6']:.3f}" if "actor/lr_1e6" in r else "—"
                tm = f"{r['timing_s/step']:.1f}s" if "timing_s/step" in r else "—"
                gn = f"{r['actor/grad_norm']:.3f}" if "actor/grad_norm" in r else "—"
                md.append(f"| {r['step']} | {sr} | {ln} | {lr} | {tm} | {gn} |")
    (dst / "train_curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# 2) Copy lightweight eval summaries (*.md, eval_*.json, summary.json, cases.json <= 10MB)
copied = []
skipped = []
for p in sorted(src.rglob("*")):
    if not p.is_file():
        continue
    if any(part.startswith("global_step_") for part in p.parts):
        continue
    if p.suffix not in (".md", ".json"):
        continue
    if p.name == "result.json" and "cases" in p.parts:
        continue  # skip 560 individual ALFWorld per-case files; summary.json has full aggregate
    sz = p.stat().st_size
    rel = p.relative_to(src)
    if sz > MAX_BYTES:
        skipped.append((str(rel), sz))
        continue
    out_p = dst / rel
    out_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, out_p)
    copied.append((str(rel), sz))

print(f"[Collect] tag={tag}: copied {len(copied)} files into {dst} (total {sum(x[1] for x in copied)/1024:.1f} KB)")
if skipped:
    print(f"[Collect] skipped {len(skipped)} files >10MB:", skipped)
PY

echo ""
echo "Ready to push lightweight results back to GitHub:"
echo "  git add results/${TAG} && git commit -m 'results: ${TAG}' && git push"
