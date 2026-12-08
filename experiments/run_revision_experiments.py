"""Revision experiments addressing red-team review (P0-2, P0-3):
  1. Main benchmark, 5 seeds, mean +- std  (seeds disjoint from the hold-out tuning seed 7)
  2. Per-workload breakdown (ToolBench / tau-bench-style / SWE-ReAct style)
  3. Ablation + V-sweep under a budget-stressed regime (budget_scale<1), with budget metrics
  4. Scale-out (workflow arrival rate and GPU pool scaled together)
  5. T4-calibrated 2-tier pool driven by live Colab measurements
All raw numbers go to results/revision_results.json; figures to results/.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stateroute import (AgentixOrchestrator, AllLLMOrchestrator, AllSLMOrchestrator, CascadeOrchestrator,
                        ContinuumOrchestrator, MultiTenantSimulator, OnlineToolLatencyPredictor,
                        OracleOfflineOrchestrator, StateRouteConfig, StateRouteOrchestrator,
                        StatelessRouteOrchestrator, StepDifficultyPredictor, default_model_tiers,
                        generate_agentic_workload)
from stateroute.models import t4_calibrated_tiers

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
EVAL_SEEDS = [42, 1024, 2026, 31337, 555]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def make_orchs(tiers, tenants, seed, include=None):
    def d():
        return StepDifficultyPredictor(0.04, seed)

    def t():
        return OnlineToolLatencyPredictor(seed=seed)

    all_o = {
        "All-SLM": lambda: AllSLMOrchestrator(tiers, tenants, d(), t()),
        "All-LLM": lambda: AllLLMOrchestrator(tiers, tenants, d(), t()),
        "RouteLLM-style": lambda: StatelessRouteOrchestrator(tiers, tenants, d(), t()),
        "Cascade": lambda: CascadeOrchestrator(tiers, tenants, d(), t()),
        "Continuum-style": lambda: ContinuumOrchestrator(tiers, tenants, d(), t()),
        "Agentix-style": lambda: AgentixOrchestrator(tiers, tenants, d(), t()),
        "StateRoute": lambda: StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=15.0), d(), t(), name="StateRoute"),
        "Oracle": lambda: OracleOfflineOrchestrator(tiers, tenants),
    }
    keys = include or list(all_o)
    return {k: all_o[k]() for k in keys}


def metrics(s, tenants, orch=None):
    over = max(s.per_tenant_avg_cost.get(t.tenant_id, 0.0) / t.budget_per_slot for t in tenants)
    out = {
        "sla": s.sla_attainment_rate * 100, "lat_sla": s.latency_sla_rate * 100, "qual_sla": s.quality_sla_rate * 100,
        "p95": s.p95_e2e_latency_s, "cost_ok": s.cost_per_successful_wf, "utility": s.total_net_utility,
        "kv_hit": s.kv_hit_rate * 100, "switch": s.tier_switch_rate * 100, "budget_ok": s.budget_compliance_rate * 100,
        "max_overspend": over, "sched_ms": s.avg_sched_overhead_ms,
        "worst_viol": max(s.per_tenant_viol_rate.values()) * 100,
    }
    if orch is not None and getattr(orch, "queue_history", None):
        out["avg_Z"] = float(np.mean([sum(r[f"Z_{u}"] for u in range(len(tenants))) for r in orch.queue_history]))
        out["avg_Y"] = float(np.mean([sum(r[f"Y_{u}"] for u in range(len(tenants))) for r in orch.queue_history]))
    return out


def agg(rows):
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0)
            for k in keys}


out = {}

# ---------------------------------------------------------------- 1+2 main & per-workload
log("main benchmark")
tiers = default_model_tiers(scale_factor=1.5)
main_rows = defaultdict(list)
wl_rows = defaultdict(lambda: defaultdict(list))
for seed in EVAL_SEEDS:
    tenants, wfs = generate_agentic_workload(num_slots=40, workflows_per_slot=14, seed=seed, burstiness=1.1)
    sim = MultiTenantSimulator(tiers, tenants)
    for name, o in make_orchs(tiers, tenants, seed).items():
        s, res = sim.run(wfs, o)
        main_rows[name].append(metrics(s, tenants, o))
        if name in ("All-LLM", "RouteLLM-style", "StateRoute"):
            by = defaultdict(list)
            for r in res:
                by[r.workload_type].append(r)
            for wt, rs in by.items():
                ok = [r for r in rs if not r.sla_violated]
                wl_rows[name][wt].append({
                    "sla": 100.0 * len(ok) / len(rs),
                    "cost": float(np.mean([r.total_cost for r in rs])),
                    "p95": float(np.quantile([r.e2e_latency_s for r in rs], 0.95)),
                })
    log(f"  seed {seed} done")
out["main"] = {k: agg(v) for k, v in main_rows.items()}
out["main_per_seed"] = {k: v for k, v in main_rows.items()}
out["workload"] = {n: {wt: agg(rs) for wt, rs in d.items()} for n, d in wl_rows.items()}

# ---------------------------------------------------------------- 3 budget-stress ablation + V sweep
log("budget-stress ablation")
BS = 0.6
abl_cfgs = {
    "StateRoute (full)": StateRouteConfig(V=15.0),
    "w/o Cache-Aware DP": StateRouteConfig(V=15.0, enable_cache_aware=False),
    "w/o DRAM Offload": StateRouteConfig(V=15.0, enable_dram_offload=False),
    "w/o Tool Predictor": StateRouteConfig(V=15.0, enable_tool_pred=False),
    "w/o Lyapunov Queues": StateRouteConfig(V=15.0, enable_lyapunov=False),
}
abl = defaultdict(list)
vsw = defaultdict(list)
for seed in EVAL_SEEDS[:3]:
    tenants, wfs = generate_agentic_workload(num_slots=60, workflows_per_slot=14, seed=seed, burstiness=1.1, budget_scale=BS)
    sim = MultiTenantSimulator(tiers, tenants)
    for label, cfg in abl_cfgs.items():
        o = StateRouteOrchestrator(tiers, tenants, cfg, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed), name=label)
        s, _ = sim.run(wfs, o)
        abl[label].append(metrics(s, tenants, o))
    for V in [0.5, 2.0, 8.0, 32.0, 128.0, 512.0]:
        o = StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=V), StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed))
        s, _ = sim.run(wfs, o)
        vsw[V].append(metrics(s, tenants, o))
    log(f"  seed {seed} done")
out["ablation_budget_stress"] = {k: agg(v) for k, v in abl.items()}
out["v_sweep_budget_stress"] = {str(k): agg(v) for k, v in vsw.items()}
out["budget_scale"] = BS

# ---------------------------------------------------------------- 4 scale-out
log("scale-out")
sc = {}
for mult in [1, 2, 4]:
    tiers_s = default_model_tiers(scale_factor=1.5 * mult)
    tenants, wfs = generate_agentic_workload(num_slots=30, workflows_per_slot=14 * mult, seed=42, burstiness=1.1)
    sim = MultiTenantSimulator(tiers_s, tenants)
    sc[mult] = {}
    for name, o in make_orchs(tiers_s, tenants, 42, include=["All-LLM", "RouteLLM-style", "StateRoute"]).items():
        s, _ = sim.run(wfs, o)
        sc[mult][name] = metrics(s, tenants, o)
    log(f"  scale x{mult} done")
out["scale_out"] = {str(k): v for k, v in sc.items()}

# ---------------------------------------------------------------- 5 T4-calibrated 2-tier
log("T4-calibrated pool")
calib = json.loads((RES / "colab_gpu_results.json").read_text(encoding="utf-8"))
t4 = t4_calibrated_tiers(calib)
t4_rows = defaultdict(list)
for seed in EVAL_SEEDS[:3]:
    tenants, wfs = generate_agentic_workload(num_slots=40, workflows_per_slot=6, seed=seed, burstiness=1.1, deadline_scale=2.2)
    sim = MultiTenantSimulator(t4, tenants)
    for name, o in make_orchs(t4, tenants, seed, include=["All-SLM", "All-LLM", "RouteLLM-style", "Cascade", "Continuum-style", "Agentix-style", "StateRoute"]).items():
        s, _ = sim.run(wfs, o)
        t4_rows[name].append(metrics(s, tenants, o))
out["t4_calibrated"] = {k: agg(v) for k, v in t4_rows.items()}
log("t4 done")

(RES / "revision_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
log("saved revision_results.json")

