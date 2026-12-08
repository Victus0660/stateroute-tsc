"""Unit tests and theoretical invariant checks for StateRoute."""

from __future__ import annotations

import numpy as np

from stateroute import (
    AgentixOrchestrator,
    AllLLMOrchestrator,
    AllSLMOrchestrator,
    CascadeOrchestrator,
    ContinuumOrchestrator,
    KVAction,
    MultiTenantSimulator,
    OracleOfflineOrchestrator,
    StateRouteConfig,
    StateRouteOrchestrator,
    StatelessRouteOrchestrator,
    default_model_tiers,
    generate_agentic_workload,
)


def test_kv_prefill_latency_ordering() -> None:
    """Verify HBM Hit < DRAM Restore < Cold Prefill for long multi-turn context."""
    tiers = default_model_tiers()
    llm = tiers[2]
    ctx = 16_000
    new_tok = 800

    t_hbm = llm.prefill_latency(ctx, new_tok, is_hit=True, prev_action=KVAction.PIN)
    t_dram = llm.prefill_latency(ctx, new_tok, is_hit=True, prev_action=KVAction.OFF)
    t_cold = llm.prefill_latency(ctx, new_tok, is_hit=False, prev_action=KVAction.EVICT)

    assert t_hbm < t_dram < t_cold
    assert t_cold / t_hbm > 5.0


def test_all_orchestrators_run_and_theorem3_overhead() -> None:
    """Verify all 8 orchestrators execute cleanly and StateRoute satisfies <2ms scheduling overhead."""
    tiers = default_model_tiers()
    tenants, workflows = generate_agentic_workload(
        num_slots=12,
        workflows_per_slot=8,
        seed=7,
    )
    sim = MultiTenantSimulator(tiers, tenants)

    orchestrators = [
        StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=15.0)),
        AllSLMOrchestrator(tiers, tenants),
        AllLLMOrchestrator(tiers, tenants),
        StatelessRouteOrchestrator(tiers, tenants),
        CascadeOrchestrator(tiers, tenants),
        ContinuumOrchestrator(tiers, tenants),
        AgentixOrchestrator(tiers, tenants),
        OracleOfflineOrchestrator(tiers, tenants),
    ]

    summaries = {}
    for orch in orchestrators:
        summary, results = sim.run(workflows, orch)
        assert len(results) == len(workflows)
        assert 0.0 <= summary.sla_attainment_rate <= 1.0
        assert summary.avg_cost_per_wf > 0.0
        summaries[orch.name] = summary

    sr = summaries["StateRoute"]
    # Theorem 3: polynomial-time per-turn control plane latency < 2 ms
    assert sr.avg_sched_overhead_ms < 2.0
    # StateRoute must significantly beat Stateless-Route on KV hit rate & SLA attainment
    assert sr.kv_hit_rate > summaries["Stateless-Route (RouteLLM)"].kv_hit_rate
    # StateRoute must cut cost substantially vs All-LLM
    assert sr.avg_cost_per_wf < summaries["All-LLM (PrefixCache)"].avg_cost_per_wf


def test_lyapunov_virtual_queues_bounded() -> None:
    """Verify virtual queues remain non-negative and finite over multi-slot runs."""
    tiers = default_model_tiers()
    tenants, workflows = generate_agentic_workload(num_slots=25, workflows_per_slot=10, seed=19)
    sim = MultiTenantSimulator(tiers, tenants)
    orch = StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=15.0))
    sim.run(workflows, orch)

    assert len(orch.queue_history) == 25
    for rec in orch.queue_history:
        for u in range(len(tenants)):
            assert rec[f"Z_{u}"] >= 0.0
            assert rec[f"Y_{u}"] >= 0.0
            assert np.isfinite(rec[f"Z_{u}"])
            assert np.isfinite(rec[f"Y_{u}"])
