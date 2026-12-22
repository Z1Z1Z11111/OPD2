#!/usr/bin/env bash
# Fast 1-step --smoke verification on 1 Ascend 910B2 NPU (tests HFRollout + FSDP + HCCL + checkpoint save).
# Usage:
#   MODEL_PATH=/root/work/zhanghan/models/webshop_7b_sft_ep2 bash scripts/npu/02_smoke_test.sh webshop
#   MODEL_PATH=/root/work/zhanghan/models/alfworld_7b_sft_ep1 ALFWORLD_DATA_DIR=/root/work/zhanghan/data/alfworld bash scripts/npu/02_smoke_test.sh alfworld
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

BENCH="${1:-webshop}"
NPU_IDS="${NPU_IDS:-${NPU_ID:-0,3,4,5}}"
export ASCEND_RT_VISIBLE_DEVICES="${NPU_IDS}"
IFS=',' read -r -a _NPU_ARR <<< "${NPU_IDS}"
export SMOKE_N_GPUS="${SMOKE_N_GPUS:-${#_NPU_ARR[@]}}"
MODEL_PATH="${MODEL_PATH:?ERROR: Please pass MODEL_PATH=/path/to/hf_model}"
OUT_DIR="outputs/smoke_npu_${BENCH}"

if [ "${BENCH}" = "webshop" ]; then
  BASE_CFG="configs/npu_7b/webshop_v32_armF_RE_100_wsd50_from0_7b_base.yaml"
  RECIPE_CFG="configs/npu_7b/webshop_v32_armF_RE_100_wsd50_from0_m128_7b_4x910b2.yaml"
  EXTRA_ARGS=()
elif [ "${BENCH}" = "alfworld" ]; then
  BASE_CFG="configs/npu_7b/alfworld_v31_armF_RE_100_wsd50_from0_7b_base.yaml"
  RECIPE_CFG="configs/npu_7b/alfworld_v31_armF_RE_100_wsd50_from0_7b_4x910b2.yaml"
  ALFWORLD_DATA_DIR="${ALFWORLD_DATA_DIR:-${REPO_ROOT}/data/alfworld}"
  EXTRA_ARGS=(--data-dir "${ALFWORLD_DATA_DIR}")
else
  echo "Usage: $0 [webshop|alfworld]" >&2
  exit 1
fi

echo "=== Running 1-step NPU smoke test (${BENCH}) on NPUs [${NPU_IDS}] (SMOKE_N_GPUS=${SMOKE_N_GPUS}) ==="
echo "MODEL_PATH=${MODEL_PATH}"
"${PYTHON}" -u -m rl.train \
  --config "${BASE_CFG}" \
  --recipe "${RECIPE_CFG}" \
  --model "${MODEL_PATH}" \
  --rl-output-dir "${OUT_DIR}" \
  --smoke \
  "${EXTRA_ARGS[@]}"

echo "=== SMOKE TEST PASSED (${BENCH}) ==="
