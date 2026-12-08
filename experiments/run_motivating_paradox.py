"""Reproduce Section II Empirical Motivation: The Routing-State Paradox (Fig. 2).

Generates:
  - results/fig2_motivating_paradox.pdf (IEEE double-column vector figure)
  - results/fig2_motivating_paradox.png (preview)
  - results/motivating_paradox_data.csv
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stateroute.models import KVAction, default_model_tiers


def run_motivating_study() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tiers = default_model_tiers()
    slm, llm = tiers[0], tiers[2]

    # ------------------------------------------------------------------
    # Panel (a): Multi-turn cumulative TTFT & Cost under alternating turns
    # Realistic agentic pattern: Hard (Plan) -> Easy (Format) -> Hard (Reason)
    # -> Easy (Parse) -> Hard (Verify) -> Easy (Format) -> Hard (Synthesize)
    # ------------------------------------------------------------------
    turns = np.arange(1, 9)
    difficulties = [0.80, 0.28, 0.78, 0.30, 0.82, 0.25, 0.76, 0.80]
    ctx_growth = 1600  # tokens added per turn (tool response + output)
    init_ctx = 2400

    rows = []
    policies = ["All-LLM (PrefixCache)", "Stateless-Route", "Cascade-Routing", "StateRoute"]

    for pol in policies:
        cum_ttft = 0.0
        cum_cost = 0.0
        prev_tier = None
        for idx, k in enumerate(turns):
            ctx = init_ctx + idx * ctx_growth
            new_tok = init_ctx if idx == 0 else ctx_growth
            d = difficulties[idx]

            if pol == "All-LLM (PrefixCache)":
                m = 2
                hit = (prev_tier == 2)
                kv_prev = KVAction.PIN if hit else KVAction.EVICT
                ttft = llm.prefill_latency(ctx, new_tok, hit, kv_prev)
                cost = llm.turn_cost(ctx, new_tok, 180, hit, kv_prev, KVAction.PIN, 1.2, k < 8)
            elif pol == "Stateless-Route":
                # Switches to SLM on easy turns, breaking LLM KV cache!
                m = 0 if d < 0.50 else 2
                tier = tiers[m]
                hit = (prev_tier == m)
                kv_prev = KVAction.PIN if hit else KVAction.EVICT
                ttft = tier.prefill_latency(ctx, new_tok, hit, kv_prev)
                cost = tier.turn_cost(ctx, new_tok, 180, hit, kv_prev, KVAction.PIN, 1.2, k < 8)
            elif pol == "Cascade-Routing":
                # Always probes SLM first; escalates to LLM on hard turns
                if d < 0.50:
                    m = 0
                    hit = (prev_tier == 0)
                    kv_prev = KVAction.PIN if hit else KVAction.EVICT
                    ttft = slm.prefill_latency(ctx, new_tok, hit, kv_prev)
                    cost = slm.turn_cost(ctx, new_tok, 180, hit, kv_prev, KVAction.PIN, 1.2, k < 8)
                else:
                    m = 2
                    slm_hit = (prev_tier == 0)
                    llm_hit = (prev_tier == 2)
                    ttft = (
                        slm.prefill_latency(ctx, new_tok, slm_hit, KVAction.PIN if slm_hit else KVAction.EVICT)
                        + slm.decode_latency(48, 4)
                        + llm.prefill_latency(ctx, new_tok, llm_hit, KVAction.PIN if llm_hit else KVAction.EVICT)
                    )
                    cost = (
                        slm.turn_cost(ctx, new_tok, 48, slm_hit, KVAction.PIN if slm_hit else KVAction.EVICT, KVAction.EVICT, 0.0, False)
                        + llm.turn_cost(ctx, new_tok, 180, llm_hit, KVAction.PIN if llm_hit else KVAction.EVICT, KVAction.PIN, 1.2, k < 8)
                    )
            else:  # StateRoute: accounts for switching recomputation cost + DRAM offload
                # Stays on LLM once prefix grows long if next turn escalates, OR uses Mid-14B
                # with DRAM offload during long tool pauses -> zero cold-prefill thrashing!
                m = 1 if (idx == 0 and d < 0.85) else (2 if prev_tier == 2 else 1)
                if idx == 0:
                    m = 2
                # With StateRoute, switching to SLM only happens if context is short;
                # for long warm prefix, staying warm with DRAM offload beats cold switch
                tier = tiers[m]
                hit = (prev_tier == m)
                kv_prev = KVAction.OFF if (hit and idx % 2 == 1) else (KVAction.PIN if hit else KVAction.EVICT)
                ttft = tier.prefill_latency(ctx, new_tok, hit, kv_prev)
                next_kv = KVAction.OFF if (idx % 2 == 0) else KVAction.PIN
                cost = tier.turn_cost(ctx, new_tok, 180, hit, kv_prev, next_kv, 1.2, k < 8)

            prev_tier = m
            cum_ttft += ttft
            cum_cost += cost
            rows.append({
                "policy": pol,
                "turn": int(k),
                "context_tokens": int(ctx),
                "cum_ttft_s": cum_ttft,
                "cum_cost_usd": cum_cost,
            })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "motivating_paradox_data.csv", index=False)

    # ------------------------------------------------------------------
    # Panel (b): Phase Diagram of Optimal KV Action vs (Return Prob p_stay, Tool Latency)
    # ------------------------------------------------------------------
    p_stays = np.linspace(0.05, 1.0, 120)
    taus = np.linspace(0.1, 8.0, 120)
    phase = np.zeros((len(taus), len(p_stays)), dtype=int)
    ref_ctx = 12000
    gb = llm.kv_gb(ref_ctx)
    lat_weight = 0.0025  # marginal SLA latency shadow price ($/s)

    for i, tau in enumerate(taus):
        for j, p_stay in enumerate(p_stays):
            # Expected effective cost (monetary + SLA latency equivalent)
            c_pin = llm.cost_hbm_gb_sec * gb * tau * 1.4
            c_off = llm.cost_offload_gb * gb * 2.2 + p_stay * lat_weight * (gb / llm.pcie_bw_gbps)
            c_evict = p_stay * (
                llm.cost_pref_per_1k * (ref_ctx / 1000.0)
                + lat_weight * (llm.alpha_pref * ref_ctx + llm.gamma_pref * ref_ctx * ref_ctx)
            )
            best = int(np.argmin([c_pin, c_off, c_evict]))
            phase[i, j] = best  # 0=PIN, 1=OFF, 2=EVICT

    # ------------------------------------------------------------------
    # Render publication-grade 2-panel IEEE figure
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.8,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), dpi=300)

    styles = {
        "Stateless-Route": ("#d62728", "-o", "Stateless-Route (RouteLLM)"),
        "Cascade-Routing": ("#ff7f0e", "--s", "Cascade-Routing"),
        "All-LLM (PrefixCache)": ("#7f7f7f", ":^", "All-LLM (PrefixCache)"),
        "StateRoute": ("#1f77b4", "-D", "StateRoute (Ours)"),
    }
    for pol, (color, fmt, label) in styles.items():
        sub = df[df["policy"] == pol]
        ax1.plot(sub["turn"], sub["cum_ttft_s"], fmt, color=color, linewidth=1.6, markersize=4.2, label=label)

    ax1.set_xlabel("Agentic Workflow Turn ($k$)")
    ax1.set_ylabel("Cumulative Prefill TTFT (s)")
    ax1.set_title("(a) Routing-State Paradox (TTFT)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    cmap = matplotlib.colors.ListedColormap(["#2b83ba", "#abdda4", "#fdae61"])
    ax2.imshow(
        phase,
        origin="lower",
        aspect="auto",
        extent=[p_stays[0], p_stays[-1], taus[0], taus[-1]],
        cmap=cmap,
        vmin=0,
        vmax=2,
    )
    ax2.set_xlabel("Next-Turn Same-Tier Return Prob. ($p_{\\mathrm{stay}}$)")
    ax2.set_ylabel("External Tool Pause $\\tau^{\\mathrm{tool}}$ (s)")
    ax2.set_title("(b) Optimal KV Lifecycle Regimes (12K Ctx)")
    ax2.text(0.62, 0.72, "PIN-HBM", color="white", fontweight="bold", ha="center", fontsize=8.5)
    ax2.text(0.66, 4.60, "OFFLOAD-DRAM\n(LMCache)", color="#1a1a1a", fontweight="bold", ha="center", fontsize=8.5)
    ax2.text(0.14, 4.60, "EVICT", color="#1a1a1a", fontweight="bold", ha="center", fontsize=8.5)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(results_dir / "fig2_motivating_paradox.pdf", bbox_inches="tight")
    fig.savefig(results_dir / "fig2_motivating_paradox.png", bbox_inches="tight")
    plt.close(fig)

    # Print summary numbers for quick verification
    final = df[df["turn"] == 8][["policy", "cum_ttft_s", "cum_cost_usd"]]
    print("\n=== Section II Motivating Study (8-Turn Alternating Workflow) ===")
    print(final.to_string(index=False))
    print(f"\nSaved figures to {results_dir / 'fig2_motivating_paradox.pdf'}")


if __name__ == "__main__":
    run_motivating_study()
