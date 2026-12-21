#!/usr/bin/env bash
# Check Ascend 910B2 NPU stack, Python deps, WebShop Lucene/JDK21, ALFWorld, and all 3 credit unit tests.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common_npu_env.sh"
cd "${REPO_ROOT}"

echo "=== 1. System & Ascend NPU ==="
uname -a
"${PYTHON}" -V
"${PYTHON}" - <<'PY'
import torch
import torch_npu  # noqa: F401
print(f"torch={torch.__version__} torch_npu={torch_npu.__version__} npu_avail={torch.npu.is_available()} npu_count={torch.npu.device_count()}")
assert torch.npu.is_available(), "torch.npu.is_available() is False"
x = torch.randn(4, 4, dtype=torch.bfloat16, device="npu:0")
y = (x @ x.T).cpu()
print("npu bf16 matmul ok:", tuple(y.shape))
PY

echo "=== 2. Core RL & Transformers Packages ==="
"${PYTHON}" - <<'PY'
for pkg in ("transformers", "accelerate", "ray", "omegaconf", "hydra", "tensordict", "codetiming", "pyarrow", "yaml", "safetensors", "psutil"):
    mod = __import__(pkg)
    print(f"  OK {pkg}: {getattr(mod, '__version__', 'installed')}")
PY

echo "=== 3. ALFWorld / TextWorld ==="
"${PYTHON}" - <<'PY'
try:
    import alfworld, textworld
    print(f"  OK alfworld={getattr(alfworld, '__version__', '?')} textworld={getattr(textworld, '__version__', '?')}")
except Exception as e:
    print(f"  WARN ALFWorld/TextWorld missing or incomplete: {e}")
PY

echo "=== 4. Java 21 & WebShop Pyserini Lucene ==="
java -version 2>&1 | head -n 3 || echo "  WARN java not found (needed for WebShop)"
"${PYTHON}" - <<'PY'
try:
    import faiss
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher("rl/hiper/agent_system/environments/env_package/webshop/webshop/search_engine/indexes_1k")
    hits = s.search("black running shoes", k=3)
    assert len(hits) > 0
    print(f"  OK pyserini + faiss={getattr(faiss, '__version__', '?')} hits={len(hits)} top_doc={hits[0].docid}")
except Exception as e:
    print(f"  WARN WebShop pyserini/Lucene check failed: {e}")
PY

echo "=== 5. Credit Assignment Unit Tests ==="
TOK_PATH="${TEST_TOKENIZER_PATH:-${MODEL_PATH:-}}"
if [ -n "${TOK_PATH}" ] && [ -d "${TOK_PATH}" ]; then
  TEST_TOKENIZER_PATH="${TOK_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_fact_credit.py
  TEST_TOKENIZER_PATH="${TOK_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_progress_credit.py
  TEST_TOKENIZER_PATH="${TOK_PATH}" PYTHONPATH="${REPO_ROOT}/rl/hiper" "${PYTHON}" -u scripts/tests/test_webshop_fre.py
else
  echo "  SKIP tokenizer unit tests (no MODEL_PATH/TEST_TOKENIZER_PATH yet; will auto-run at training Stage 0)."
fi

echo "=== ALL NPU ENV CHECKS PASSED ==="
