"""Tune StateRoute hyper-parameter quality_weight on a held-out seed (7), disjoint from evaluation seeds."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stateroute import (MultiTenantSimulator, StateRouteConfig, StateRouteOrchestrator,
                        StepDifficultyPredictor, OnlineToolLatencyPredictor,
                        default_model_tiers, generate_agentic_workload)

TUNE_SEED = 7
tiers = default_model_tiers(scale_factor=1.5)
tenants, wfs = generate_agentic_workload(num_slots=40, workflows_per_slot=14, seed=TUNE_SEED, burstiness=1.1)
sim = MultiTenantSimulator(tiers, tenants)
for qw in [1.0, 1.5, 2.0, 3.0, 5.0]:
    o = StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=15.0, quality_weight=qw),
                               StepDifficultyPredictor(0.04, TUNE_SEED), OnlineToolLatencyPredictor(seed=TUNE_SEED))
    s, _ = sim.run(wfs, o)
    print(f"qw={qw:3.1f} SLA={s.sla_attainment_rate*100:5.1f} lat={s.latency_sla_rate*100:5.1f} "
          f"qual={s.quality_sla_rate*100:5.1f} util={s.total_net_utility:6.2f} cost/ok={s.cost_per_successful_wf:.4f} "
          f"budget={s.budget_compliance_rate*100:5.1f}", flush=True)
