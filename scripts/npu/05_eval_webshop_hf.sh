#!/usr/bin/env bash
# Zero-vLLM WebShop dev(200) + test(500) evaluator on Ascend 910B2 NPU (HF bf16 batched backend).
# Usage:
#   bash scripts/npu/05_eval_webshop_hf.sh <MODEL_DIR> <LABEL> <OUT_DIR> [NPU_ID=6] [HF_BS=32]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

MODEL_DIR="${1:?Usage: $0 <MODEL_DIR> <LABEL> <OUT_DIR> [NPU_ID=6] [HF_BS=32]}"
LABEL="${2:?Missing LABEL}"
OUT_DIR="${3:?Missing OUT_DIR}"
NPU_ID="${4:-6}"
HF_BS="${5:-32}"

export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
mkdir -p "${OUT_DIR}"

echo "=== WebShop HF NPU Eval: ${LABEL} on NPU ${NPU_ID} (bs=${HF_BS}) ==="
"${PYTHON}" -u scripts/eval/run_webshop_500_eval.py \
  --model "${MODEL_DIR}" \
  --label "${LABEL}" \
  --split dev \
  --mode full \
  --backend hf \
  --hf-batch-size "${HF_BS}" \
  --save-cases-dir "${OUT_DIR}/dev200_cases" \
  --out-json "${OUT_DIR}/eval_dev200.json" \
  --out-md "${OUT_DIR}/eval_dev200.md"

"${PYTHON}" -u scripts/eval/run_webshop_500_eval.py \
  --model "${MODEL_DIR}" \
  --label "${LABEL}" \
  --split test \
  --mode full \
  --backend hf \
  --hf-batch-size "${HF_BS}" \
  --save-cases-dir "${OUT_DIR}/test500_cases" \
  --out-json "${OUT_DIR}/eval_test500.json" \
  --out-md "${OUT_DIR}/eval_test500.md"

cat "${OUT_DIR}/eval_dev200.md"
cat "${OUT_DIR}/eval_test500.md"
