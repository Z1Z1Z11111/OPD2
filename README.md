# OPD2 — Dual-Channel Segmented Credit Assignment (`F-RE`) on Huawei Ascend 910B2 (NPU)

Minimal, self-contained repository exported specifically for running the **two 7B 100-step (`S0 → S100 WSD50`)** `F-RE` experiments (**WebShop 7B** + **ALFWorld 7B**) on **Huawei Ascend 910B2 (`aarch64`, `PyTorch 2.4.0 + torch_npu 2.4.0.post2`, `CANN 8.0.RC3`)** via pure CLI.

- **Zero `vLLM` / `flash_attn` dependency**: uses `verl` native `HFRollout` (`rollout.name=hf`, `sdpa`, `bf16`, `trainer.device=npu`) and batched HuggingFace NPU evaluators so `torch==2.4.0` + `torch-npu==2.4.0.post2` remain untouched.
- **Exact frozen `F-RE` algorithm**: identical credit assignment (`Fact` + `Progress` + `Explore`), WSD50 LR schedule (`1e-6 → 1e-7`), PPO asymmetric clip (`0.2 / 0.28`), and `low_var_kl` (`0.01`).

---

## 1. Clone & One-Shot Environment Setup (in Ascend 910B2 Container)

```bash
mkdir -p /root/work/zhanghan && cd /root/work/zhanghan
git clone https://github.com/Z1Z1Z11111/OPD2.git
cd OPD2

# Install missing Python deps + ARM64 OpenJDK 21 (strictly locks torch==2.4.0 & torch-npu)
bash scripts/npu/01_setup_env.sh
```

> Recommended credential helper for pushing `results/` back without storing plaintext tokens on disk:
> ```bash
> git config credential.helper 'cache --timeout=7200'
> ```

---

## 2. Place External Weights & Data (Not in GitHub)

Transfer these two SFT starting checkpoints (~14.4 GB each) via object storage / `mc` to `/root/work/zhanghan/models/`:
1. **WebShop 7B SFT v3.2 ep2** → `/root/work/zhanghan/models/webshop_7b_sft_ep2`
2. **ALFWorld 7B SFT v3.1 r2 ep1** → `/root/work/zhanghan/models/alfworld_7b_sft_ep1`

And for ALFWorld game files (~`data/alfworld/json_2.1.1`), either copy them to `/root/work/zhanghan/data/alfworld` or run:
```bash
ALFWORLD_DATA=/root/work/zhanghan/data/alfworld alfworld-download
```
*(WebShop `data/webshop/canonical_split_1k_seed0.json` and 1K Lucene index are already bundled in this repo.)*

---

## 3. Fast 1-Step Smoke Test (Verify NPU / HCCL / HFRollout Before Full Run)

```bash
MODEL_PATH=/root/work/zhanghan/models/webshop_7b_sft_ep2 \
  bash scripts/npu/02_smoke_test.sh webshop

MODEL_PATH=/root/work/zhanghan/models/alfworld_7b_sft_ep1 \
  ALFWORLD_DATA_DIR=/root/work/zhanghan/data/alfworld \
  bash scripts/npu/02_smoke_test.sh alfworld
```

---

## 4. Launch 7B `F-RE` Continuous `S0 → S100 WSD50` (4×910B2, Background CLI)

Use 4 NPUs (`0,3,4,5`) for training (power-of-2 matches `batch_size=16`, `ppo_mini_batch_size=128`), keeping NPUs `6,7` free for parallel evaluation.

### A. WebShop 7B `F-RE` S0→S100 (automatically runs `dev200` + `test500` eval after S100)
```bash
BG=1 NPU_IDS="0,3,4,5" \
  MODEL_PATH=/root/work/zhanghan/models/webshop_7b_sft_ep2 \
  bash scripts/npu/03_run_webshop_7b_s100.sh
```

### B. ALFWorld 7B `F-RE` S0→S100 (automatically runs `valid_seen (140)` 4-run eval after S100)
```bash
BG=1 NPU_IDS="0,3,4,5" \
  MODEL_PATH=/root/work/zhanghan/models/alfworld_7b_sft_ep1 \
  ALFWORLD_DATA_DIR=/root/work/zhanghan/data/alfworld \
  bash scripts/npu/04_run_alfworld_7b_s100.sh
```

Monitor anytime:
```bash
npu-smi info
tail -f outputs/ws_v32_armF_RE_100_wsd50_from0_m128_s0_7b_npu/train_webshop_7b_s0.log
```

---

## 5. Evaluate Any Intermediate Checkpoint on Spare NPUs (`6,7`) & Push Results Back

```bash
# Evaluate WebShop S50 or SFT S0 on NPU 6
bash scripts/npu/05_eval_webshop_hf.sh \
  /path/to/hf_model WS_7B_S50 outputs/eval_ws_7b_s50 6 32

# Evaluate ALFWorld valid_seen(140) on NPUs 6,7 in parallel
ALFWORLD_DATA_DIR=/root/work/zhanghan/data/alfworld \
  bash scripts/npu/06_eval_alfworld_hf.sh \
  /path/to/hf_model ALF_7B_S50 outputs/eval_alf_7b_s50 6,7 16

# Collect lightweight curves & eval summaries (<=10MB) and push back to GitHub
bash scripts/npu/07_collect_results.sh outputs/ws_v32_armF_RE_100_wsd50_from0_m128_s0_7b_npu ws_7b_fre_s100_s0
git add results/ws_7b_fre_s100_s0 && git commit -m "results: ws 7b fre s100 s0" && git push
```
