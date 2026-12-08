"""Figures for the revised evaluation, from results/revision_results.json."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
d = json.loads((RES / "revision_results.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "serif", "font.size": 8.2, "axes.labelsize": 8.8, "axes.titlesize": 9, "legend.fontsize": 7})

# ---- Fig A: main comparison with std error bars
names = ["All-SLM", "All-LLM", "RouteLLM-style", "Cascade", "Continuum-style", "Agentix-style", "StateRoute", "Oracle"]
short = ["All-SLM", "All-LLM", "RouteLLM", "Cascade", "Continuum", "Agentix", "StateRoute", "Oracle"]
cols = ["#999999", "#7f7f7f", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#1f77b4", "#2ca02c"]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), dpi=300)
for ax, key, title, ylab in [(axs[0], "sla", "(a) E2E SLA attainment", "%"), (axs[1], "utility", "(b) Net utility", "\\$"), (axs[2], "budget_ok", "(c) Budget compliance", "% tenants")]:
    mu = [d["main"][n][key][0] for n in names]
    sd = [d["main"][n][key][1] for n in names]
    ax.bar(range(len(names)), mu, yerr=sd, color=cols, edgecolor="black", linewidth=0.4, capsize=2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_title(title); ax.set_ylabel(ylab); ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout(w_pad=1.2)
fig.savefig(RES / "fig_main_comparison.pdf", bbox_inches="tight"); fig.savefig(RES / "fig_main_comparison.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig B: ablation (SLA, utility, overspend) + V sweep
abl = d["ablation_budget_stress"]
labels = list(abl.keys())
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), dpi=300)
for ax, key, title in [(axs[0], "utility", "(a) Ablation: net utility (\\$)"), (axs[1], "max_overspend", "(b) Ablation: worst-tenant\nbudget overspend (x)")]:
    mu = [abl[l][key][0] for l in labels]; sd = [abl[l][key][1] for l in labels]
    ax.barh(range(len(labels)), mu, xerr=sd, color=["#1f77b4", "#e377c2", "#ff7f0e", "#bcbd22", "#d62728"], edgecolor="black", linewidth=0.4, capsize=2)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels if ax is axs[0] else [""] * len(labels)); ax.invert_yaxis()
    ax.set_title(title); ax.grid(axis="x", linestyle="--", alpha=0.35)
axs[1].set_xlim(0, max(abl[l]["max_overspend"][0] for l in labels) * 1.25)
vs = sorted(d["v_sweep_budget_stress"], key=float)
V = [float(v) for v in vs]
ax = axs[2]; ax2 = ax.twinx()
ax.semilogx(V, [d["v_sweep_budget_stress"][v]["utility"][0] for v in vs], "-o", color="#1f77b4", markersize=3.5, label="Net utility")
ax2.semilogx(V, [d["v_sweep_budget_stress"][v]["avg_Z"][0] for v in vs], "--s", color="#d62728", markersize=3.5, label="avg $Z$")
ax.set_xlabel("$V$"); ax.set_ylabel("Net utility (\\$)", color="#1f77b4"); ax2.set_ylabel("Time-avg. $\\sum_u Z_u$", color="#d62728")
ax.set_title("(c) $V$ sweep (tight budget)"); ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout(w_pad=1.0)
fig.savefig(RES / "fig_ablation_and_lyapunov.pdf", bbox_inches="tight"); fig.savefig(RES / "fig_ablation_and_lyapunov.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig C: per-workload SLA and scale-out utility
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=300)
wts = ["toolbench", "taubench", "swe_react"]; wl = ["ToolBench-style", "$\\tau$-bench-style", "SWE-ReAct-style"]
w = 0.26
for i, (n, c) in enumerate([("All-LLM", "#7f7f7f"), ("RouteLLM-style", "#d62728"), ("StateRoute", "#1f77b4")]):
    axs[0].bar(np.arange(3) + (i - 1) * w, [d["workload"][n][t]["sla"][0] for t in wts], w, yerr=[d["workload"][n][t]["sla"][1] for t in wts], color=c, edgecolor="black", linewidth=0.4, capsize=2, label=n)
axs[0].set_xticks(range(3)); axs[0].set_xticklabels(wl); axs[0].set_ylabel("E2E SLA attainment (%)"); axs[0].set_title("(a) Per-workload SLA attainment"); axs[0].legend(loc="lower left"); axs[0].grid(axis="y", linestyle="--", alpha=0.35)
mults = sorted(d["scale_out"], key=int)
for n, c, f in [("All-LLM", "#7f7f7f", ":^"), ("RouteLLM-style", "#d62728", "-o"), ("StateRoute", "#1f77b4", "-D")]:
    axs[1].plot([int(m) for m in mults], [d["scale_out"][m][n]["utility"] / int(m) for m in mults], f, color=c, label=n, markersize=4)
axs[1].set_xscale("log", base=2); axs[1].set_xticks([int(m) for m in mults]); axs[1].set_xticklabels([f"x{m}" for m in mults])
axs[1].set_xlabel("Load and GPU pool scale"); axs[1].set_ylabel("Net utility per scale unit (\\$)"); axs[1].set_title("(b) Scale-out (1 seed)"); axs[1].legend(loc="center right"); axs[1].grid(True, linestyle="--", alpha=0.35)
plt.tight_layout(w_pad=1.5)
fig.savefig(RES / "fig_workload_scaleout.pdf", bbox_inches="tight"); fig.savefig(RES / "fig_workload_scaleout.png", bbox_inches="tight"); plt.close(fig)
print("figures ok")

