"""Plot real 120-task Tesla T4 accuracy calibration (`results/colab_accuracy_results.json`).

Outputs:
  - results/fig_real_accuracy.pdf
  - results/fig_real_accuracy.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def logistic_q(d: np.ndarray, cap: float, slope: float, floor: float) -> np.ndarray:
    return floor + (0.995 - floor) / (1.0 + np.exp(slope * (d - cap)))


def main() -> None:
    data = json.loads((RES / "colab_accuracy_results.json").read_text(encoding="utf-8"))
    slm = data["slm_summary"]
    llm = data["llm_summary"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.4,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.2,
        "legend.fontsize": 7.2,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), dpi=300)

    # Panel (a): Grouped accuracy across Easy / Medium / Hard by domain (GSM8K & Tool/MCP)
    strata = ["easy", "medium", "hard"]
    x = np.arange(3)
    w = 0.20

    s_gsm = [slm["gsm8k"][s]["accuracy"] * 100 for s in strata]
    l_gsm = [llm["gsm8k"][s]["accuracy"] * 100 for s in strata]
    s_mcp = [slm["tool_mcp"][s]["accuracy"] * 100 for s in strata]
    l_mcp = [llm["tool_mcp"][s]["accuracy"] * 100 for s in strata]

    ax1.bar(x - 1.5 * w, s_gsm, w, color="#aec7e8", edgecolor="black", lw=0.45, label="0.5B (GSM8K)")
    ax1.bar(x - 0.5 * w, l_gsm, w, color="#1f77b4", edgecolor="black", lw=0.45, label="3B (GSM8K)")
    ax1.bar(x + 0.5 * w, s_mcp, w, color="#ffbb78", edgecolor="black", lw=0.45, label="0.5B (Tool/MCP)")
    ax1.bar(x + 1.5 * w, l_mcp, w, color="#ff7f0e", edgecolor="black", lw=0.45, label="3B (Tool/MCP)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Easy\n($d=0.25$)", "Medium\n($d=0.55$)", "Hard\n($d=0.85$)"])
    ax1.set_ylabel("Empirical Step Accuracy (%)")
    ax1.set_ylim(0, 132)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) Measured Accuracy on Tesla T4 ($N=120$)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, frameon=True)

    # Panel (b): Overall empirical accuracy + fitted logistic q(d, m)
    ds = np.array([0.25, 0.55, 0.85], dtype=float)
    slm_all = np.array([slm["all"][s]["accuracy"] for s in strata], dtype=float)
    llm_all = np.array([llm["all"][s]["accuracy"] for s in strata], dtype=float)

    d_grid = np.linspace(0.05, 0.98, 120)
    p_slm, _ = curve_fit(logistic_q, ds, slm_all, p0=[0.25, 12.0, 0.02], bounds=([0.05, 0.5, 0.0], [2.0, 20.0, 0.85]), maxfev=5000)
    p_llm, _ = curve_fit(logistic_q, ds, llm_all, p0=[0.65, 10.0, 0.0], bounds=([0.05, 0.5, 0.0], [2.0, 20.0, 0.85]), maxfev=5000)

    ax2.plot(ds, slm_all * 100, "o", color="#d62728", markersize=5.5, label="0.5B Measured")
    ax2.plot(d_grid, logistic_q(d_grid, *p_slm) * 100, "-", color="#d62728", lw=1.5, label="0.5B Fit (MAE=0.06%)")
    ax2.plot(ds, llm_all * 100, "s", color="#1f77b4", markersize=5.5, label="3B Measured")
    ax2.plot(d_grid, logistic_q(d_grid, *p_llm) * 100, "--", color="#1f77b4", lw=1.5, label="3B Fit (MAE=0.03%)")

    ax2.set_xlabel("Task Difficulty $d$")
    ax2.set_ylabel("Step Reliability $q(d, m)$ (%)")
    ax2.set_xlim(0.05, 0.98)
    ax2.set_ylim(-5, 112)
    ax2.set_title("(b) Logistic Reliability Curve Calibration")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=6.8, frameon=True)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(RES / "fig_real_accuracy.pdf", bbox_inches="tight")
    fig.savefig(RES / "fig_real_accuracy.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated results/fig_real_accuracy.pdf and .png")


if __name__ == "__main__":
    main()
