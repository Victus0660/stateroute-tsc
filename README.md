# StateRoute: State-Aware Multi-Tier Orchestration for Agentic LLM Services under End-to-End SLA and Budget Constraints

Target Venue: **IEEE Transactions on Services Computing (TSC)** (CCF-A / JCR Q1, 14-page double-column IEEEtran limit)

## Overview

`StateRoute` addresses the **Routing–State Paradox** in multi-tenant, multi-turn tool-interleaved agentic LLM services:
- **Stateless model routers** (e.g., RouteLLM, Cascade Routing) switch between SLMs and LLMs per turn without modeling cross-model KV-cache invalidation, triggering expensive full-context prefill recomputation and SLO violations.
- **State-aware single-model serving engines** (e.g., SGLang RadixAttention, vLLM APC, Continuum) preserve KV caches across tool pauses but lock workflows onto expensive large models, violating tenant monetary/compute budgets.

`StateRoute` jointly optimizes **(1) per-turn heterogeneous model tier routing**, **(2) tool-pause KV-cache lifecycle management (Pin-HBM / Offload-DRAM / Evict)**, and **(3) slack-aware workflow priority scheduling** using a **Lyapunov Drift-Plus-Penalty** outer controller coupled with a **Cache-Aware Switching-Cost Dynamic Programming** inner solver.

## Repository Structure

```text
.
├── README.md
├── pyproject.toml
├── theory/
│   └── problem_formulation_and_proofs.md   # Formal system model, P1 formulation, Theorems 1-4 proofs
├── src/
│   └── stateroute/
│       ├── __init__.py
│       ├── models.py                       # Hardware, model tiers, KV states, agentic workflow traces
│       ├── predictors.py                   # Online EWMA/Quantile tool-latency & step-difficulty estimators
│       ├── scheduler.py                    # StateRoute-Opt (Lyapunov + Switching-Cost DP) + 6 Baselines + Oracle
│       ├── simulator.py                    # Trace-calibrated discrete-event multi-tenant simulator
│       └── vllm_gateway.py                 # Live vLLM/SGLang + LMCache HTTP orchestrator prototype
├── experiments/
│   ├── run_motivating_paradox.py           # Reproduces Sec. II Routing-State Paradox + generates Fig. 2
│   ├── run_full_benchmark.py               # Runs 7 baselines + ablations + sensitivity sweeps (Sec. VI)
│   └── motivating_vllm_live.py             # Live GPU benchmark runner against vLLM/SGLang + LMCache endpoints
├── tests/
│   └── test_stateroute.py                  # Unit & theoretical-invariant tests (pytest)
├── results/                                # Auto-generated CSV metrics & publication-grade PDF/PNG figures
└── paper/
    ├── main.tex                            # IEEEtran (journal) master manuscript (<= 14 pages)
    ├── references.bib                      # Verified bibliography (IEEE TSC + SOSP/OSDI/NSDI/ICLR)
    └── sections/                           # Modular LaTeX sections (01_intro.tex .. 08_conclusion.tex)
```

## Quick Start

### 1. Run Unit Tests & Theoretical Verification
```powershell
pytest -v
```

### 2. Reproduce the Routing–State Paradox (Motivating Experiment, Sec. II)
```powershell
python experiments/run_motivating_paradox.py
```

### 3. Run Comparative Benchmark & Ablations (Sec. VI Preview)
```powershell
python experiments/run_full_benchmark.py
```

### 4. Run Live Multi-GPU Prototype (on a GPU Server with vLLM/SGLang + LMCache)
```bash
# Start Tier-1 SLM (e.g., Qwen2.5-7B-Instruct) on GPU 0 (port 8001)
# Start Tier-2 LLM (e.g., Qwen2.5-32B-Instruct-AWQ) on GPU 1 (port 8002)
python experiments/motivating_vllm_live.py --slm-url http://localhost:8001/v1 --llm-url http://localhost:8002/v1
```
