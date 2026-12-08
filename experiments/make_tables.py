"""Generate LaTeX tables directly from results/revision_results.json (no manual transcription)."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results" / "revision_results.json").read_text(encoding="utf-8"))
out = ROOT / "paper" / "tables"
out.mkdir(parents=True, exist_ok=True)


def pm(m, k, f="{:.1f}"):
    return (f + "$\\pm$" + f).format(m[k][0], m[k][1])


def best_idx(rows, key, hi=True, exclude=()):
    vals = [(r[1][key][0], i) for i, r in enumerate(rows) if r[0] not in exclude]
    return (max if hi else min)(vals)[1]


def table(rows, cols, caption, label, exclude=("All-SLM", "Oracle"), star=True):
    """cols: list of (header, key, fmt, higher_is_better)"""
    best = {c[1]: best_idx(rows, c[1], c[3], exclude) for c in cols}
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", "\\toprule",
             "\\textbf{Method} & " + " & ".join(f"\\textbf{{{c[0]}}}" for c in cols) + " \\\\", "\\midrule"]
    for i, (name, m) in enumerate(rows):
        cells = []
        for h, k, f, hi in cols:
            s = pm(m, k, f)
            if star and best[k] == i:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        lines.append(name.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        if name in ("Agentix-style",):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)


label_map = {"All-SLM": "All-SLM", "All-LLM": "All-LLM (prefix cache)", "RouteLLM-style": "RouteLLM-style", "Cascade": "Cascade", "Continuum-style": "Continuum-style",
             "Agentix-style": "Agentix-style", "StateRoute": "\\textbf{StateRoute}", "Oracle": "Oracle (offline, upper bound)"}
order = ["All-SLM", "All-LLM", "RouteLLM-style", "Cascade", "Continuum-style", "Agentix-style", "StateRoute", "Oracle"]
cols = [("E2E SLA (\\%)", "sla", "{:.1f}", True), ("Lat.\\ SLA (\\%)", "lat_sla", "{:.1f}", True), ("Qual.\\ SLA (\\%)", "qual_sla", "{:.1f}", True),
        ("P95 (s)", "p95", "{:.1f}", False), ("Cost/succ.\\ (\\$)", "cost_ok", "{:.4f}", False), ("Utility (\\$)", "utility", "{:.2f}", True), ("Budget ok (\\%)", "budget_ok", "{:.1f}", True)]
rows = [(label_map[n], d["main"][n]) for n in order]
# best-marking uses internal names; rebuild with original keys for exclusion
rows_int = [(n, d["main"][n]) for n in order]
best = {c[1]: best_idx(rows_int, c[1], c[3], ("All-SLM", "Oracle")) for c in cols}
lines = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Main multi-tenant results, mean$\\pm$std over 5 seeds (simulator, three-tier pool). Bold: best among online methods excluding the degenerate All-SLM; Oracle is an offline reference.}",
         "\\label{tab:main_results}", "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
         "\\textbf{Method} & " + " & ".join(f"\\textbf{{{c[0]}}}" for c in cols) + " \\\\", "\\midrule"]
for i, (n, m) in enumerate(rows_int):
    cells = []
    for h, k, f, hi in cols:
        s = pm(m, k, f)
        if best[k] == i:
            s = "\\textbf{" + s + "}"
        cells.append(s)
    lines.append(label_map[n] + " & " + " & ".join(cells) + " \\\\")
    if n == "Agentix-style":
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(out / "main_table.tex").write_text("\n".join(lines), encoding="utf-8")

# T4 table
t4_order = ["All-SLM", "All-LLM", "RouteLLM-style", "Cascade", "Continuum-style", "Agentix-style", "StateRoute"]
rows_int = [(n, d["t4_calibrated"][n]) for n in t4_order]
best = {c[1]: best_idx(rows_int, c[1], c[3], ("All-SLM",)) for c in cols}
lines = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Two-tier pool whose latency, PCIe and KV parameters are fitted to the live Tesla T4 measurements (3 seeds, mean$\\pm$std). Prices and the quality curve are scaled from the default tiers (not measured).}",
         "\\label{tab:t4_results}", "\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
         "\\textbf{Method} & " + " & ".join(f"\\textbf{{{c[0]}}}" for c in cols) + " \\\\", "\\midrule"]
for i, (n, m) in enumerate(rows_int):
    cells = []
    for h, k, f, hi in cols:
        s = pm(m, k, f)
        if best[k] == i:
            s = "\\textbf{" + s + "}"
        cells.append(s)
    lines.append(label_map[n] + " & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(out / "t4_table.tex").write_text("\n".join(lines), encoding="utf-8")

# Ablation table (single column)
abl = d["ablation_budget_stress"]
lines = ["\\begin{table}[t]", "\\centering",
         f"\\caption{{Ablation under a tight-budget regime (budget scale {d['budget_scale']}, 3 seeds, mean$\\pm$std). Overspend is the worst tenant's average per-slot cost divided by its budget.}}",
         "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
         "\\textbf{Variant} & \\textbf{SLA (\\%)} & \\textbf{Utility (\\$)} & \\textbf{Overspend ($\\times$)} \\\\", "\\midrule"]
for n, m in abl.items():
    lines.append(f"{n} & {pm(m, 'sla')} & {pm(m, 'utility', '{:.2f}')} & {pm(m, 'max_overspend', '{:.2f}')} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(out / "ablation_table.tex").write_text("\n".join(lines), encoding="utf-8")

# key numbers for text
sr, rl, al = d["main"]["StateRoute"], d["main"]["RouteLLM-style"], d["main"]["All-LLM"]
nums = {
    "sr_util": sr["utility"][0], "rl_util": rl["utility"][0], "al_util": al["utility"][0],
    "util_gain_rl": 100 * (sr["utility"][0] / rl["utility"][0] - 1), "util_gain_al": sr["utility"][0] / al["utility"][0],
    "cost_red_al": 100 * (1 - sr["cost_ok"][0] / al["cost_ok"][0]), "cost_red_rl": 100 * (1 - sr["cost_ok"][0] / rl["cost_ok"][0]),
    "sched_ms": sr["sched_ms"][0], "sr_sla": sr["sla"][0], "rl_sla": rl["sla"][0], "sr_lat": sr["lat_sla"][0], "rl_lat": rl["lat_sla"][0],
    "sr_qual": sr["qual_sla"][0], "rl_qual": rl["qual_sla"][0], "sr_budget": sr["budget_ok"][0], "rl_budget": rl["budget_ok"][0],
    "sr_switch": sr["switch"][0], "rl_switch": rl["switch"][0], "sr_kv": sr["kv_hit"][0], "rl_kv": rl["kv_hit"][0],
    "oracle_frac": 100 * sr["utility"][0] / d["main"]["Oracle"]["utility"][0],
}
(ROOT / "results" / "paper_numbers.json").write_text(json.dumps(nums, indent=2), encoding="utf-8")
print(json.dumps(nums, indent=2))
