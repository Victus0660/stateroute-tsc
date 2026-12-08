import json
d = json.load(open("results/revision_results.json"))
def row(name, m, keys):
    return name.ljust(20) + " ".join(f"{k}={m[k][0]:8.2f}+-{m[k][1]:5.2f}" for k in keys if k in m)
print("== ABLATION budget-stress", d["budget_scale"])
for n, m in d["ablation_budget_stress"].items():
    print(row(n, m, ["sla","utility","cost_ok","max_overspend","worst_viol","avg_Z"]))
print("== V sweep")
for v, m in d["v_sweep_budget_stress"].items():
    print(("V="+v).ljust(10), " ".join(f"{k}={m[k][0]:8.3f}" for k in ["utility","sla","avg_Z","avg_Y","max_overspend","cost_ok"]))
print("== SCALE")
for s, r in d["scale_out"].items():
    for n, m in r.items():
        print("x"+s, n.ljust(16), f"sla={m['sla']:.1f} util={m['utility']:.1f} cost_ok={m['cost_ok']:.4f} p95={m['p95']:.1f} sched={m['sched_ms']:.2f}ms")
print("== T4")
for n, m in d["t4_calibrated"].items():
    print(row(n, m, ["sla","lat_sla","qual_sla","p95","cost_ok","utility","budget_ok"]))
