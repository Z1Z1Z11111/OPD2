#!/usr/bin/env bash
# One-shot dependency installer for Huawei Ascend 910B2 (aarch64, PyTorch 2.4.0 + torch_npu 2.4.0.post2 + CANN 8.0.RC3).
# STRICTLY locks torch & torch-npu versions via pip constraints so CANN 8.0.RC3 is never broken.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

echo "=== Step 1: Detect & lock existing torch / torch-npu versions ==="
CONSTRAINTS_FILE="/tmp/opd2_npu_pip_constraints.txt"
"${PYTHON}" - "${CONSTRAINTS_FILE}" <<'PY'
import sys, torch, torch_npu
out = sys.argv[1]
lines = [
    f"torch=={torch.__version__.split('+')[0]}",
    f"torch-npu=={torch_npu.__version__}",
]
try:
    import torchvision
    lines.append(f"torchvision=={torchvision.__version__.split('+')[0]}")
except ImportError:
    pass
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Locked constraints:\n" + "\n".join(lines))
PY

echo "=== Step 2: Install ARM64 system prerequisites (build tools + OpenJDK 21 for WebShop) ==="
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake git curl unzip openjdk-21-jdk || \
    echo "WARN: apt-get install partially failed; if Java 21 is missing, install Temurin ARM64 JDK21 into /root/work/zhanghan/jdk21."
else
  echo "INFO: apt-get not available; ensure gcc/cmake and ARM64 OpenJDK 21 are installed."
fi

# Re-source so newly installed JAVA_HOME is picked up
source "${REPO_ROOT}/scripts/npu/common_npu_env.sh"

echo "=== Step 3: Install core RL / veRL / Transformers packages (torch locked!) ==="
PIP_FLAGS=(-c "${CONSTRAINTS_FILE}")
"${PYTHON}" -m pip install --upgrade pip wheel setuptools
"${PYTHON}" -m pip install "${PIP_FLAGS[@]}" \
  "transformers==4.46.3" \
  "tokenizers>=0.20,<0.22" \
  "accelerate>=0.34,<1.2" \
  "safetensors>=0.4.3" \
  "sentencepiece" \
  "einops" \
  "pyyaml==6.0.3" \
  "omegaconf>=2.3.0" \
  "hydra-core>=1.3.2" \
  "codetiming>=1.4.0" \
  "tensordict>=0.5.0,<0.7.0" \
  "ray[default]>=2.34.0,<2.45.0" \
  "pyarrow>=15.0.0" \
  "pandas>=2.0.0" \
  "numpy>=1.26.0,<2.0.0" \
  "datasets>=2.20.0" \
  "peft>=0.12.0" \
  "psutil" \
  "tqdm>=4.66,<5" \
  "matplotlib>=3.8,<4" \
  "scipy"

echo "=== Step 4: Install ALFWorld + TextWorld (pure text PDDL) ==="
"${PYTHON}" -m pip install "${PIP_FLAGS[@]}" \
  "gymnasium>=0.29" \
  "alfworld==0.4.2" \
  "textworld[pddl]==1.7.0"

echo "=== Step 5: Install WebShop dependencies (faiss-cpu + pyserini + text utils) ==="
"${PYTHON}" -m pip install "${PIP_FLAGS[@]}" \
  "faiss-cpu" \
  "flask" \
  "rich" \
  "rank-bm25" \
  "cleantext" \
  "beautifulsoup4" \
  "spacy" \
  "pyserini"

echo "=== Step 6: Verify torch/torch_npu stayed intact and run 00_check_env.sh ==="
bash "${REPO_ROOT}/scripts/npu/00_check_env.sh"
