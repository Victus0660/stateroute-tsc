# Experimental Reproduction & Live Multi-GPU Testbed Guide

This guide covers both **(A) Trace-Calibrated Local Simulation** (runs on any CPU/laptop in ~30 seconds) and **(B) Live Multi-GPU Testbed Deployment** (vLLM/SGLang + LMCache on 2–4 GPUs for real TTFT/TPOT/SLA verification in IEEE TSC Section VI).

---

## A. Local Calibrated Simulation & Figure Generation

```powershell
# 1. Run unit tests & Theorem 3 overhead check
pytest -v

# 2. Reproduce Section II Motivating Study (Fig. 2: Routing-State Paradox + KV Phase Diagram)
python experiments/run_motivating_paradox.py

# 3. Run full 8-method comparative benchmark, 4-variant ablation, Theorem 2 (V-sweep), and Theorem 4 (noise sweep)
python experiments/run_full_benchmark.py
```

All raw CSV tables and publication-ready IEEE double-column vector PDFs (`*.pdf`) + PNG previews (`*.png`) are written to `results/`.

---

## B. Live Multi-GPU Testbed Setup (Phase 2–3 Real Prototype)

### Recommended Hardware Configurations
- **Config 1 (2× RTX 4090 24GB / 2× L40S 48GB)**:
  - GPU 0 (Port `8001`): `Qwen/Qwen2.5-7B-Instruct` (FP16)
  - GPU 1 (Port `8002`): `Qwen/Qwen2.5-32B-Instruct-AWQ` (4-bit AWQ)
- **Config 2 (2× A100 80GB or 4× A100 80GB)**:
  - GPU 0 (Port `8001`): `Qwen/Qwen2.5-7B-Instruct`
  - GPU 1 (Port `8002`): `Qwen/Qwen2.5-14B-Instruct`
  - GPU 2–3 (Port `8003`): `Qwen/Qwen2.5-72B-Instruct-AWQ` or `Qwen/Qwen2.5-32B-Instruct`

### Step 1: Launch Heterogeneous vLLM Servers with Prefix Caching (+ Optional LMCache)

```bash
# Install vLLM + LMCache on your Linux GPU host
pip install vllm lmcache aiohttp

# Terminal 1: Tier-1 SLM (GPU 0)
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct \
    --port 8001 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.88

# Terminal 2: Tier-2 Large LLM (GPU 1) with Automatic Prefix Caching
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
    --port 8002 \
    --quantization awq \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.88
```

*(To enable GPU HBM $\leftrightarrow$ CPU DRAM KV offloading via LMCache, pass `--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'` and set `LMCACHE_LOCAL_CPU=True`, `LMCACHE_MAX_LOCAL_CPU_SIZE=64.0`.)*

### Step 2: Run Live Routing–State Paradox Measurement

```bash
python experiments/motivating_vllm_live.py \
    --slm-url http://localhost:8001/v1 --slm-model Qwen/Qwen2.5-7B-Instruct \
    --llm-url http://localhost:8002/v1 --llm-model Qwen/Qwen2.5-32B-Instruct-AWQ \
    --max-tokens 128 --tool-pause-s 1.0
```

This records real streaming TTFT and end-to-end turn latencies to `results/live_vllm_motivating_trace.json`, which you can directly plug into `src/stateroute/models.py` (`alpha_pref`, `gamma_pref`, `eta_dec`) to report **simulator calibration error (< 5%)** in Section VI of your IEEE TSC paper!
