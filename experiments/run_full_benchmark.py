"""Run full comparative evaluation, ablation study, and theoretical sensitivity sweeps (Sec. VI).

Outputs:
  - results/main_benchmark_summary.csv
  - results/ablation_summary.csv
  - results/lyapunov_V_sweep.csv
  - results/predictor_noise_sweep.csv
  - results/fig_main_comparison.pdf / .png
  - results/fig_ablation_and_lyapunov.pdf / .png
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stateroute import (
    AgentixOrchestrator,
    AllLLMOrchestrator,
    AllSLMOrchestrator,
    CascadeOrchestrator,
    ContinuumOrchestrator,
    MultiTenantSimulator,
    OnlineToolLatencyPredictor,
    OracleOfflineOrchestrator,
    StateRouteConfig,
    StateRouteOrchestrator,
    StatelessRouteOrchestrator,
    StepDifficultyPredictor,
    default_model_tiers,
    generate_agentic_workload,
)


def run_all() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 1024, 2026]
    tiers = default_model_tiers(scale_factor=1.5)

    # ------------------------------------------------------------------
    # 1. Main Benchmark: StateRoute vs. 7 Baselines (3 random seeds)
    # ------------------------------------------------------------------
    main_rows: List[Dict[str, float | str]] = []
    for seed in seeds:
        tenants, workflows = generate_agentic_workload(
            num_slots=40,
            workflows_per_slot=14,
            num_tenants=3,
            workload_mix="mixed",
            seed=seed,
            burstiness=1.1,
        )
        sim = MultiTenantSimulator(tiers, tenants)

        candidates = [
            AllSLMOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            AllLLMOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            StatelessRouteOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            CascadeOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            ContinuumOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            AgentixOrchestrator(tiers, tenants, StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed)),
            StateRouteOrchestrator(tiers, tenants, StateRouteConfig(V=15.0), StepDifficultyPredictor(0.04, seed), OnlineToolLatencyPredictor(seed=seed), name="StateRoute (Ours)"),
            OracleOfflineOrchestrator(tiers, tenants),
        ]

        for orch in candidates:
            s, _ = sim.run(workflows, orch)
            main_rows.append({
                "seed": seed,
                "method": s.orchestrator_name,
                "sla_attainment_pct": s.sla_attainment_rate * 100.0,
                "lat_sla_pct": s.latency_sla_rate * 100.0,
                "qual_sla_pct": s.quality_sla_rate * 100.0,
                "avg_e2e_s": s.avg_e2e_latency_s,
                "p95_e2e_s": s.p95_e2e_latency_s,
                "avg_cost_usd": s.avg_cost_per_wf,
                "cost_per_succ_usd": s.cost_per_successful_wf,
                "net_utility": s.total_net_utility,
                "kv_hit_pct": s.kv_hit_rate * 100.0,
                "tier_switch_pct": s.tier_switch_rate * 100.0,
                "recomp_ratio": s.recomp_token_ratio,
                "sched_ms": s.avg_sched_overhead_ms,
                "budget_ok_pct": s.budget_compliance_rate * 100.0,
            })

    df_main_raw = pd.DataFrame(main_rows)
    df_main = (
        df_main_raw.groupby("method", sort=False)
        .agg(["mean", "std"])
    )
    df_main_flat = pd.DataFrame({
        col: df_main[(col, "mean")] for col in [
            "sla_attainment_pct", "lat_sla_pct", "qual_sla_pct", "avg_e2e_s",
            "p95_e2e_s", "avg_cost_usd", "cost_per_succ_usd", "net_utility",
            "kv_hit_pct", "tier_switch_pct", "recomp_ratio", "sched_ms", "budget_ok_pct"
        ]
    }).reset_index()
    df_main_flat.to_csv(results_dir / "main_benchmark_summary.csv", index=False)

    print("\n=== Main Multi-Tenant Benchmark (Mean over 3 Seeds) ===")
    cols_show = ["method", "sla_attainment_pct", "p95_e2e_s", "cost_per_succ_usd", "net_utility", "kv_hit_pct", "sched_ms"]
    print(df_main_flat[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ------------------------------------------------------------------
    # 2. Ablation Study (4 component removals)
    # ------------------------------------------------------------------
    tenants_a, wfs_a = generate_agentic_workload(num_slots=40, workflows_per_slot=14, seed=42, burstiness=1.1)
    sim_a = MultiTenantSimulator(tiers, tenants_a)

    ablation_configs = [
        ("StateRoute (Full)", StateRouteConfig(V=15.0)),
        ("w/o Cache-Aware DP", StateRouteConfig(V=15.0, enable_cache_aware=False)),
        ("w/o DRAM Offload", StateRouteConfig(V=15.0, enable_dram_offload=False)),
        ("w/o Tool Predictor", StateRouteConfig(V=15.0, enable_tool_pred=False)),
        ("w/o Lyapunov Queues", StateRouteConfig(V=15.0, enable_lyapunov=False)),
    ]
    abl_rows = []
    for label, cfg in ablation_configs:
        orch = StateRouteOrchestrator(tiers, tenants_a, cfg, StepDifficultyPredictor(0.04, 42), OnlineToolLatencyPredictor(seed=42), name=label)
        s, _ = sim_a.run(wfs_a, orch)
        abl_rows.append({
            "variant": label,
            "sla_attainment_pct": s.sla_attainment_rate * 100.0,
            "cost_per_succ_usd": s.cost_per_successful_wf,
            "net_utility": s.total_net_utility,
            "kv_hit_pct": s.kv_hit_rate * 100.0,
            "p95_e2e_s": s.p95_e2e_latency_s,
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(results_dir / "ablation_summary.csv", index=False)
    print("\n=== Ablation Study ===")
    print(df_abl.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ------------------------------------------------------------------
    # 3. Theorem 2 Verification: Lyapunov Parameter V Sweep
    # ------------------------------------------------------------------
    v_rows = []
    for V_val in [1.0, 3.0, 8.0, 15.0, 30.0, 60.0]:
        orch = StateRouteOrchestrator(tiers, tenants_a, StateRouteConfig(V=V_val), StepDifficultyPredictor(0.04, 42), OnlineToolLatencyPredictor(seed=42))
        s, _ = sim_a.run(wfs_a, orch)
        avg_z = float(np.mean([sum(rec[f"Z_{u}"] for u in range(len(tenants_a))) for rec in orch.queue_history]))
        v_rows.append({
            "V": V_val,
            "net_utility": s.total_net_utility,
            "sla_attainment_pct": s.sla_attainment_rate * 100.0,
            "avg_budget_queue_Z": avg_z,
            "avg_cost_usd": s.avg_cost_per_wf,
        })
    df_v = pd.DataFrame(v_rows)
    df_v.to_csv(results_dir / "lyapunov_V_sweep.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Theorem 4 Verification: Predictor Noise Sweep
    # ------------------------------------------------------------------
    n_rows = []
    for eps_d in [0.0, 0.04, 0.08, 0.12, 0.18]:
        orch = StateRouteOrchestrator(
            tiers,
            tenants_a,
            StateRouteConfig(V=15.0),
            StepDifficultyPredictor(noise_std=eps_d, seed=42),
            OnlineToolLatencyPredictor(noise_std=eps_d * 1.5, seed=42),
        )
        s, _ = sim_a.run(wfs_a, orch)
        n_rows.append({
            "noise_eps": eps_d,
            "sla_attainment_pct": s.sla_attainment_rate * 100.0,
            "net_utility": s.total_net_utility,
            "cost_per_succ_usd": s.cost_per_successful_wf,
        })
    df_n = pd.DataFrame(n_rows)
    df_n.to_csv(results_dir / "predictor_noise_sweep.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Generate Publication-Grade Figures
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.5,
    })

    # Figure A: Main Benchmark Comparison (SLA Attainment vs Cost per Successful Workflow + Net Utility)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=300)
    short_names = [
        "All-SLM", "All-LLM", "RouteLLM", "Cascade",
        "Continuum", "Agentix", "StateRoute", "Oracle"
    ]
    colors = ["#999999", "#7f7f7f", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#1f77b4", "#2ca02c"]
    x = np.arange(len(short_names))

    bars1 = ax1.bar(x, df_main_flat["sla_attainment_pct"], color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=32, ha="right")
    ax1.set_ylabel("End-to-End SLA Attainment (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) End-to-End SLA Attainment Rate")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    bars2 = ax2.bar(x, df_main_flat["net_utility"], color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=32, ha="right")
    ax2.set_ylabel("Total Net System Utility ($)")
    ax2.set_title("(b) Net System Utility (Revenue - Cost)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.axhline(0.0, color="black", linewidth=0.7)

    plt.tight_layout()
    fig.savefig(results_dir / "fig_main_comparison.pdf", bbox_inches="tight")
    fig.savefig(results_dir / "fig_main_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure B: Ablation Study + Lyapunov [O(1/V), O(V)] Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), dpi=300)
    y_pos = np.arange(len(df_abl))
    abl_colors = ["#1f77b4", "#e377c2", "#ff7f0e", "#bcbd22", "#d62728"]
    ax1.barh(y_pos, df_abl["sla_attainment_pct"], color=abl_colors, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_abl["variant"])
    ax1.invert_yaxis()
    ax1.set_xlabel("End-to-End SLA Attainment (%)")
    ax1.set_xlim(0, 105)
    ax1.set_title("(a) Component Ablation Study")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    l1 = ax2.plot(df_v["V"], df_v["net_utility"], "-o", color="#1f77b4", linewidth=1.6, label="Net Utility ($)")
    l2 = ax2_r.plot(df_v["V"], df_v["avg_budget_queue_Z"], "--s", color="#d62728", linewidth=1.6, label="Budget Backlog $Z(t)$")
    ax2.set_xlabel("Lyapunov Control Parameter $V$")
    ax2.set_ylabel("Net System Utility ($)", color="#1f77b4")
    ax2_r.set_ylabel("Avg. Budget Deficit Queue $Z$", color="#d62728")
    ax2.set_title("(b) Theorem 2: $[O(1/V), O(V)]$ Trade-off")
    ax2.grid(True, linestyle="--", alpha=0.35)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right")

    plt.tight_layout()
    fig.savefig(results_dir / "fig_ablation_and_lyapunov.pdf", bbox_inches="tight")
    fig.savefig(results_dir / "fig_ablation_and_lyapunov.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nAll CSVs and vector figures generated in: {results_dir}")


if __name__ == "__main__":
    run_all()
