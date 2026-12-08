"""Generate publication-grade real GPU validation figure from results/colab_gpu_results.json.

Outputs:
  - results/fig_real_gpu_testbed.pdf
  - results/fig_real_gpu_testbed.png
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate_from_colab import fit_tier_parameters


def main() -> None:
    results_dir = ROOT / "results"
    in_path = results_dir / "colab_gpu_results.json"
    data = json.loads(in_path.read_text(encoding="utf-8"))

    llm_records = [r for r in data["prefill_calibration"] if r["tier"] == "LLM"]
    llm_records.sort(key=lambda r: r["approx_tokens"])
    fitted = fit_tier_parameters(llm_records)

    toks = np.array([r["approx_tokens"] for r in llm_records], dtype=float)
    cold = np.array([r["cold_ttft_s"] for r in llm_records], dtype=float)
    hbm = np.array([r["warm_ttft_s"] for r in llm_records], dtype=float)
    dram = np.array([r["dram_restore_ttft_s"] for r in llm_records], dtype=float)

    x_smooth = np.linspace(toks[0], toks[-1], 120)
    y_fit = (
        fitted["alpha_pref"] * x_smooth
        + fitted["gamma_pref"] * (x_smooth ** 2)
        + fitted["beta_pref"]
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.6,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.3,
        "legend.fontsize": 7.3,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=300)

    # Panel (a): Real T4 KV Regimes & Analytical Fit (Qwen2.5-3B)
    ax1.plot(toks / 1000.0, cold, "o", color="#d62728", markersize=5.2, label="Measured Cold Prefill")
    ax1.plot(
        x_smooth / 1000.0,
        y_fit,
        "-",
        color="#d62728",
        linewidth=1.5,
        label=f"Analytical Fit (MAPE={fitted['calibration_mape_pct']:.2f}%)",
    )
    ax1.plot(
        toks / 1000.0,
        dram,
        "--s",
        color="#ff7f0e",
        linewidth=1.5,
        markersize=4.5,
        label=f"DRAM-Restore (PCIe {data['pcie_h2d_gbps']} GB/s)",
    )
    ax1.plot(
        toks / 1000.0,
        hbm,
        "-D",
        color="#1f77b4",
        linewidth=1.5,
        markersize=4.3,
        label="HBM-Pinned KV Hit",
    )

    # Annotate 4K speedups cleanly
    sp_hbm = cold[-1] / hbm[-1]
    sp_dram = cold[-1] / dram[-1]
    ax1.annotate(
        f"{sp_dram:.1f}x vs. Cold",
        xy=(toks[-1] / 1000.0, dram[-1]),
        xytext=(2.55, 0.56),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=0.9),
        fontsize=7.6,
        fontweight="bold",
        color="#b85600",
    )
    ax1.annotate(
        f"{sp_hbm:.1f}x vs. Cold",
        xy=(toks[-1] / 1000.0, hbm[-1]),
        xytext=(2.55, 0.28),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9),
        fontsize=7.6,
        fontweight="bold",
        color="#1f77b4",
    )

    ax1.set_xlabel("Prefix Context Length (K tokens)")
    ax1.set_ylabel("Prefill / Restore TTFT (s)")
    ax1.set_title("(a) Real T4 KV Regimes & Fit (Qwen2.5-3B)")
    ax1.set_xlim(0.3, 4.35)
    ax1.set_ylim(0.0, 2.08)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Live 6-Turn Routing-State Paradox on Tesla T4
    paradox = data["paradox_experiment"]
    styles = [
        ("Cascade-Routing", "#ff7f0e", "--s", "Cascade-Routing"),
        ("Stateless-Route (Alternating)", "#d62728", "-o", "Stateless-Route (Alternating)"),
        ("All-LLM (PrefixCache)", "#7f7f7f", ":^", "All-LLM (PrefixCache)"),
        ("StateRoute (DRAM-Offload)", "#1f77b4", "-D", "StateRoute (DRAM-Offload)"),
    ]
    for key, color, fmt, label in styles:
        if key not in paradox:
            continue
        tr = paradox[key]
        turns = [p["turn"] for p in tr]
        cum_ttft = [p["cum_ttft_s"] for p in tr]
        ax2.plot(turns, cum_ttft, fmt, color=color, linewidth=1.6, markersize=4.5, label=label)

    ax2.set_xlabel("Agentic Workflow Turn ($k$)")
    ax2.set_ylabel("Cumulative TTFT (s)")
    ax2.set_title("(b) Live 6-Turn Paradox on Tesla T4")
    ax2.set_xticks([1, 2, 3, 4, 5, 6])
    ax2.set_ylim(0.0, 4.9)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(results_dir / "fig_real_gpu_testbed.pdf", bbox_inches="tight")
    fig.savefig(results_dir / "fig_real_gpu_testbed.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated results/fig_real_gpu_testbed.pdf and .png")


if __name__ == "__main__":
    main()
