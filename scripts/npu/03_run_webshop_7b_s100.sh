#!/usr/bin/env bash
# Pure-CLI launcher for WebShop 7B Arm F-RE Continuous S0->S100 WSD50 on 4x Ascend 910B2 (64GB).
# Usage (foreground or background with BG=1):
#   BG=1 NPU_IDS="0,3,4,5" MODEL_PATH=/root/work/zhanghan/models/webshop_7b_sft_ep2 \
#     bash scripts/npu/03_run_webshop_7b_s100.sh
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

NPU_IDS="${NPU_IDS:-0,3,4,5}"
TRAIN_SEED="${TRAIN_SEED:-0}"
MODEL_PATH="${MODEL_PATH:?ERROR: Please pass MODEL_PATH=/path/to/webshop_7b_sft_v3_2_ep2/hf_model}"
OUT_DIR="${OUT_DIR:-outputs/ws_v32_armF_RE_100_wsd50_from0_m128_s${TRAIN_SEED}_7b_npu}"
BG="${BG:-0}"

mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/train_webshop_7b_s${TRAIN_SEED}.log"
PID_FILE="${OUT_DIR}/train_webshop_7b_s${TRAIN_SEED}.pid"
RUN_DIR_FILE="${OUT_DIR}/run_dir_latest.txt"

if [ "${BG}" = "1" ]; then
  echo "Launching WebShop 7B F-RE S0->S100 in background on NPUs [${NPU_IDS}]..."
  echo "  Log: ${REPO_ROOT}/${LOG_FILE}"
  echo "  PID file: ${REPO_ROOT}/${PID_FILE}"
  BG=0 NPU_IDS="${NPU_IDS}" TRAIN_SEED="${TRAIN_SEED}" MODEL_PATH="${MODEL_PATH}" OUT_DIR="${OUT_DIR}" \
    nohup bash "${BASH_SOURCE[0]}" > "${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
  echo "Started PID=$(cat "${PID_FILE}"). Monitor with: tail -f ${LOG_FILE}"
  exit 0
fi

export ASCEND_RT_VISIBLE_DEVICES="${NPU_IDS}"

echo "=== WEBSHOP 7B ARM F-RE S0->S100 WSD50 (4x910B2 NPU, HFRollout, seed=${TRAIN_SEED}) START ==="
date
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "OUT_DIR=${OUT_DIR}"
test -f "${MODEL_PATH}/config.json"
test -f "${JVM_PATH:-/nonexistent}" || echo "WARN: JVM_PATH not found; ensure OpenJDK 21 is installed"

echo "=== STAGE 0: PREFLIGHT UNIT TESTS ==="
TEST_TOKENIZER_PATH="${MODEL_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_webshop_fre.py
TEST_TOKENIZER_PATH="${MODEL_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_fact_credit.py
TEST_TOKENIZER_PATH="${MODEL_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_progress_credit.py

echo "=== STAGE 1: GRPO TRAINING S0->S100 WSD50 ==="
T0=$(date +%s)
"${PYTHON}" -u -m rl.train \
  --config configs/npu_7b/webshop_v32_armF_RE_100_wsd50_from0_7b_base.yaml \
  --recipe configs/npu_7b/webshop_v32_armF_RE_100_wsd50_from0_m128_7b_4x910b2.yaml \
  --model "${MODEL_PATH}" \
  --seed "${TRAIN_SEED}" \
  --rl-output-dir "${OUT_DIR}" \
  --run-dir-file "${RUN_DIR_FILE}"
T1=$(date +%s)
echo "TRAIN_WALL_SEC=$((T1 - T0))"

RUN_DIR="$(cat "${RUN_DIR_FILE}")"
CKPT_100="${RUN_DIR}/global_step_100/actor/huggingface"
echo "RESOLVED RUN_DIR=${RUN_DIR}"
echo "RESOLVED CKPT_100=${CKPT_100}"

echo "=== STAGE 2: EVAL DEV(200) & TEST(500) ON CKPT_100 (HF NPU BACKEND) ==="
IFS=',' read -r -a NPU_ARR <<< "${NPU_IDS}"
EVAL_NPU="${NPU_ARR[0]}"
bash "${REPO_ROOT}/scripts/npu/05_eval_webshop_hf.sh" \
  "${CKPT_100}" \
  "WS_V32_FRE_WSD50_7B_NPU_s100_seed${TRAIN_SEED}" \
  "${OUT_DIR}/eval_s100" \
  "${EVAL_NPU}"

echo "=== WEBSHOP 7B ARM F-RE S0->S100 ALL DONE ==="
date
