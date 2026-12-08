"""Fig. 1: StateRoute system architecture (vector PDF)."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.size": 6.9})
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")


def box(x, y, w, h, text, fc="#e8f1fa", ec="#1f4e79", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#333333"))


box(0.5, 34, 19.2, 10, "Tenants\n(Gold, Silver, Bronze)\nSLA and budget", fc="#fff4e0", ec="#b36b00")
box(22.8, 34, 20.5, 10, "Agentic gateway\nsession tracker:\ncontext, tier, KV")
box(48, 34, 22, 10, "Online predictors\nstep difficulty,\ntool latency (EWMA)")
box(75, 34, 24, 10, "Virtual queues\nbudget deficit $Z_u(t)$\nSLA debt $Y_u(t)$", fc="#eaf6ea", ec="#2e7d32")
box(27, 17, 46, 12, "StateRoute-Opt controller\nLyapunov prices + cache-aware DP\n$\\rightarrow$ tier $m_{i,k}$, KV action $c_{i,k}$,\nslack priority $\\pi_{i,k}$", fc="#fde8e8", ec="#b71c1c", bold=True)
box(0.5, 17, 20, 12, "Cluster state\nHBM / DRAM use,\nqueue wait,\nconcurrency", fc="#f1ecf8", ec="#5e35b1")
box(78, 17, 21, 12, "Tiered KV manager\nPIN (HBM), OFFLOAD\n(host DRAM), EVICT", fc="#f1ecf8", ec="#5e35b1")
box(2, 2, 20, 9, "SLM tier\n(e.g., 0.5B-7B)", fc="#e0f2f1", ec="#00695c")
box(27, 2, 20, 9, "Mid tier\n(e.g., 14B)", fc="#e0f2f1", ec="#00695c")
box(52, 2, 20, 9, "LLM tier\n(e.g., 3B-32B)", fc="#e0f2f1", ec="#00695c")
box(78, 2, 21, 9, "Tool / MCP services\n(DB, REST, search,\ncode sandbox)", fc="#fff4e0", ec="#b36b00")

arrow(19.6, 39, 22.4, 39)
arrow(43.4, 39, 47.6, 39)
arrow(32, 33.6, 42, 29.4)
arrow(59, 33.6, 55, 29.4)
arrow(87, 33.6, 73.4, 27)
arrow(20.9, 23, 26.6, 23)
arrow(73.4, 23, 77.6, 23)
arrow(36, 16.6, 13, 11.4)
arrow(46, 16.6, 37, 11.4)
arrow(58, 16.6, 62, 11.4)
arrow(72.4, 7.8, 77.6, 7.8)
arrow(77.6, 4.8, 72.4, 4.8)
arrow(88, 16.6, 70, 11.4)
fig.savefig(ROOT / "results" / "fig1_architecture.pdf", bbox_inches="tight")
fig.savefig(ROOT / "results" / "fig1_architecture.png", bbox_inches="tight")
print("ok")

