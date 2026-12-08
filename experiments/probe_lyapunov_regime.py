"""Find the operating regime in which the budget virtual queue Z_u(t) is actually active."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from stateroute import (MultiTenantSimulator, StateRouteConfig, StateRouteOrchestrator,
                        StepDifficultyPredictor, OnlineToolLatencyPredictor,
                        default_model_tiers, generate_agentic_workload)

tiers = default_model_tiers(scale_factor=1.5)
for bs in [0.6, 0.8, 1.0]:
    for vs in [1.0, 4.0]:
        for ly in [True, False]:
            ov, ut, sl = [], [], []
            for seed in [42, 1024]:
                tenants, wfs = generate_agentic_workload(num_slots=60, workflows_per_slot=14, seed=seed,
                                                         burstiness=1.1, budget_scale=bs, violation_scale=vs)
                sim = MultiTenantSimulator(tiers, tenants)
                o = StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=2.0, enable_lyapunov=ly),
                                           StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed))
                s, _ = sim.run(wfs, o)
                ov.append(max(s.per_tenant_avg_cost[t.tenant_id] / t.budget_per_slot for t in tenants))
                ut.append(s.total_net_utility); sl.append(s.sla_attainment_rate * 100)
            print(f"budget={bs} viol_scale={vs} lyap={ly!s:5} overspend={np.mean(ov):.2f} util={np.mean(ut):6.2f} sla={np.mean(sl):5.1f}", flush=True)
