#!/usr/bin/env bash
# Shared runtime environment setup for Huawei Ascend 910B2 (aarch64, CANN 8.0.RC3, PyTorch 2.4.0 + torch_npu).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT

# 1) Source Ascend CANN toolkit if present
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  # set_env.sh may reference unset vars, so temporarily relax -u
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

# 2) Auto-detect ARM64 OpenJDK 21 (for WebShop pyserini/Lucene)
if [ -z "${JAVA_HOME:-}" ]; then
  for cand in \
    /usr/lib/jvm/java-21-openjdk-arm64 \
    /usr/lib/jvm/java-21-openjdk-amd64 \
    /root/work/zhanghan/jdk21 \
    "${REPO_ROOT}/.local_jdk21"; do
    if [ -d "${cand}" ] && [ -x "${cand}/bin/java" ]; then
      export JAVA_HOME="${cand}"
      break
    fi
  done
fi
if [ -n "${JAVA_HOME:-}" ] && [ -f "${JAVA_HOME}/lib/server/libjvm.so" ]; then
  export JVM_PATH="${JAVA_HOME}/lib/server/libjvm.so"
  export LD_LIBRARY_PATH="${JAVA_HOME}/lib:${JAVA_HOME}/lib/server:${LD_LIBRARY_PATH:-}"
  export PATH="${JAVA_HOME}/bin:${PATH}"
fi

# 3) Standard RL / HCCL / WebShop runtime env vars
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export SWANLAB_MODE=local
export TOKENIZERS_PARALLELISM=false
export WEBSHOP_ENVS_PER_WORKER="${WEBSHOP_ENVS_PER_WORKER:-16}"
export _JAVA_OPTIONS="${_JAVA_OPTIONS:--XX:+UseSerialGC -Xmx512m}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_WHITELIST_DISABLE="${HCCL_WHITELIST_DISABLE:-1}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}"
export RAY_OBJECT_STORE_MB="${RAY_OBJECT_STORE_MB:-16384}"
export PYTHON="${PYTHON:-python}"

unset RAY_ADDRESS || true
unset PYTORCH_CUDA_ALLOC_CONF || true
