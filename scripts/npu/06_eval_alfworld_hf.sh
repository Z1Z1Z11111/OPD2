#!/usr/bin/env bash
# Zero-vLLM ALFWorld valid_seen(140) 4-run evaluator (greedy + 3x t=0.4) on Ascend 910B2 NPU (HF bf16 batched).
# Usage:
#   ALFWORLD_DATA_DIR=/root/work/zhanghan/data/alfworld \
#     bash scripts/npu/06_eval_alfworld_hf.sh <MODEL_DIR> <LABEL> <OUT_DIR> [NPU_IDS="6,7"] [BATCH_SIZE=16]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

MODEL_DIR="${1:?Usage: $0 <MODEL_DIR> <LABEL> <OUT_DIR> [NPU_IDS=6,7] [BATCH_SIZE=16]}"
LABEL="${2:?Missing LABEL}"
OUT_DIR="${3:?Missing OUT_DIR}"
NPU_IDS="${4:-6,7}"
BATCH_SIZE="${5:-16}"
ALFWORLD_DATA_DIR="${ALFWORLD_DATA_DIR:-${REPO_ROOT}/data/alfworld}"

mkdir -p "${OUT_DIR}"
IFS=',' read -r -a NPU_ARR <<< "${NPU_IDS}"
NPU0="${NPU_ARR[0]}"
NPU1="${NPU_ARR[1]:-${NPU_ARR[0]}}"

run_one_eval() {
  local run_name="$1"
  local temp="$2"
  local seed="$3"
  local npu_id="$4"
  local run_out="${OUT_DIR}/${run_name}"
  rm -rf "${run_out}"
  ASCEND_RT_VISIBLE_DEVICES="${npu_id}" \
  ALFWORLD_DATA="${ALFWORLD_DATA_DIR}" \
  EVAL_BACKEND=hf \
  EVAL_HF_BATCH_SIZE="${BATCH_SIZE}" \
  "${PYTHON}" - "${MODEL_DIR}" "${ALFWORLD_DATA_DIR}" "${run_out}" "${temp}" "${seed}" "${BATCH_SIZE}" <<'PY'
import json, sys, time
from pathlib import Path
import yaml

model_dir, data_dir, out_dir, temp, seed, bs = (
    sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)
cfg = yaml.safe_load(Path("configs/alfworld_self_memory_v3_1_eval50.yaml").read_text(encoding="utf-8"))
cfg.update({
    "model": model_dir,
    "data_dir": data_dir,
    "device": "npu:0",
    "inference_backend": "hf",
    "split": "eval_in_distribution",
    "start_case": 0,
    "end_case": None,
    "task_types": [1, 2, 3, 4, 5, 6],
    "temperature": temp,
    "seed": seed,
    "batch_size": bs,
    "no_progress": True,
})

from alfworld_env import ALFWorldEnv
from batched_evaluate import evaluate_batched
from model import ModelCaller

t0 = time.time()
caller = ModelCaller(cfg)
results = evaluate_batched(cfg, caller, Path(out_dir), ALFWorldEnv)
wall = round(time.time() - t0, 1)
n = len(results)
won = sum(1 for r in results if r["success"])
avg_steps = round(sum(r["steps"] for r in results) / max(1, n), 2)
print(f"[ALFWorld Eval] {Path(out_dir).name}: SR={100.0*won/max(1,n):.2f}% ({won}/{n}) | AvgSteps={avg_steps} | {wall}s", flush=True)
PY
}

echo "=== ALFWorld valid_seen(140) HF NPU Eval: ${LABEL} on NPUs [${NPU0}, ${NPU1}] (bs=${BATCH_SIZE}) ==="
if [ "${NPU0}" != "${NPU1}" ]; then
  run_one_eval "greedy" "0.0" "0" "${NPU0}" &
  P0=$!
  run_one_eval "t04_s0" "0.4" "0" "${NPU1}" &
  P1=$!
  wait "${P0}" "${P1}"

  run_one_eval "t04_s1" "0.4" "1" "${NPU0}" &
  P2=$!
  run_one_eval "t04_s2" "0.4" "2" "${NPU1}" &
  P3=$!
  wait "${P2}" "${P3}"
else
  run_one_eval "greedy" "0.0" "0" "${NPU0}"
  run_one_eval "t04_s0" "0.4" "0" "${NPU0}"
  run_one_eval "t04_s1" "0.4" "1" "${NPU0}"
  run_one_eval "t04_s2" "0.4" "2" "${NPU0}"
fi

"${PYTHON}" - "${OUT_DIR}" "${LABEL}" "${MODEL_DIR}" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

out_dir = Path(sys.argv[1])
label = sys.argv[2]
model_dir = sys.argv[3]

runs = {}
for name in ("greedy", "t04_s0", "t04_s1", "t04_s2"):
    s = json.loads((out_dir / name / "summary.json").read_text(encoding="utf-8"))
    n = int(s["completed_cases"])
    w = int(s["successes"])
    runs[name] = {
        "n": n,
        "won": w,
        "sr_pct": round(100.0 * w / max(1, n), 2),
        "avg_steps": round(float(s["total_steps"]) / max(1, n), 2),
        "by_task_type": s.get("by_task_type", {}),
    }

s_keys = ("t04_s0", "t04_s1", "t04_s2")
sr_m = round(float(np.mean([runs[k]["sr_pct"] for k in s_keys])), 2)
sr_sd = round(float(np.std([runs[k]["sr_pct"] for k in s_keys])), 2)
st_m = round(float(np.mean([runs[k]["avg_steps"] for k in s_keys])), 2)

summary = {
    "label": label,
    "model": model_dir,
    "split": "valid_seen",
    "runs": runs,
    "t04_3seed": {"sr_mean": sr_m, "sr_std": sr_sd, "avg_steps_mean": st_m},
}
(out_dir / "eval_seen_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

md = [
    f"# ALFWorld `valid_seen (140)` Evaluation: `{label}`",
    "",
    "| Mode | SR (%) | Won / Total | Avg Steps |",
    "|---|---:|---:|---:|",
]
for name in ("greedy", "t04_s0", "t04_s1", "t04_s2"):
    r = runs[name]
    md.append(f"| `{name}` | **{r['sr_pct']:.2f}%** | {r['won']}/{r['n']} | {r['avg_steps']:.2f} |")
md.append(f"| **`t=0.4` 3-seed mean ± std** | **{sr_m:.2f} ± {sr_sd:.2f}%** | — | {st_m:.2f} |")
md_txt = "\n".join(md) + "\n"
(out_dir / "eval_seen_summary.md").write_text(md_txt, encoding="utf-8")
print(md_txt, flush=True)
PY
