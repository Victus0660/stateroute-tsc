"""Fit simulator hardware parameters (alpha_pref, gamma_pref, beta_pref, eta_dec, pcie_bw)
from live Google Colab vLLM measurements (`results/colab_gpu_results.json`).

Usage:
  python experiments/calibrate_from_colab.py --input results/colab_gpu_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import nnls


def fit_tier_parameters(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Fit non-negative prefill coefficients [alpha, gamma, beta] and decode latency eta_dec."""
    lengths = np.array([float(r["approx_tokens"]) for r in records], dtype=float)
    cold_ttfts = np.array([float(r["cold_ttft_s"]) for r in records], dtype=float)

    # Design matrix: T_cold(L) = alpha * L + gamma * L^2 + beta
    design = np.column_stack([lengths, lengths ** 2, np.ones_like(lengths)])
    coeffs, _ = nnls(design, cold_ttfts)
    alpha_pref, gamma_pref, beta_pref = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))

    preds = design @ coeffs
    mape_pct = float(np.mean(np.abs(preds - cold_ttfts) / np.maximum(1e-6, cold_ttfts)) * 100.0)

    # Decode time per output chunk (approx 1 token per SSE chunk)
    eta_vals = [
        float(r["decode_s"]) / max(1.0, float(r["chunks"]))
        for r in records
        if float(r.get("chunks", 0)) > 0
    ]
    eta_dec = float(np.median(eta_vals)) if eta_vals else 0.015

    return {
        "alpha_pref": alpha_pref,
        "gamma_pref": gamma_pref,
        "beta_pref": beta_pref,
        "eta_dec": eta_dec,
        "calibration_mape_pct": mape_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate StateRoute ModelTier parameters from Colab GPU results")
    parser.add_argument(
        "--input",
        default="results/colab_gpu_results.json",
        help="Path to colab_gpu_results.json downloaded from Google Colab",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {in_path}. Please run experiments/StateRoute_Colab_GPU_Experiment.ipynb on Google Colab "
            "and place colab_gpu_results.json in results/."
        )

    data = json.loads(in_path.read_text(encoding="utf-8"))
    print(f"=== Hardware Calibration Report ({data.get('gpu_name', 'Unknown GPU')}, {data.get('vram_gb', '?')} GB VRAM) ===")
    print(f"SLM: {data.get('slm_model')} | LLM: {data.get('llm_model')}")
    print(f"Measured PCIe Bandwidth: H2D={data.get('pcie_h2d_gbps')} GB/s, D2H={data.get('pcie_d2h_gbps')} GB/s\n")

    cal_records = data.get("prefill_calibration", [])
    for tier in ["SLM", "LLM"]:
        sub = [r for r in cal_records if r.get("tier") == tier]
        if not sub:
            print(f"[{tier}] No calibration records found.")
            continue
        fitted = fit_tier_parameters(sub)
        print(f"[{tier}] Fitted ModelTier Parameters (MAPE = {fitted['calibration_mape_pct']:.2f}%):")
        print(
            f"    alpha_pref={fitted['alpha_pref']:.6e}, "
            f"gamma_pref={fitted['gamma_pref']:.6e}, "
            f"beta_pref={fitted['beta_pref']:.4f}, "
            f"eta_dec={fitted['eta_dec']:.5f}, "
            f"pcie_bw_gbps={data.get('pcie_h2d_gbps', 12.0)}"
        )
        max_rec = max(sub, key=lambda r: r.get("approx_tokens", 0))
        cold_s = float(max_rec.get("cold_ttft_s", 0.0))
        warm_s = float(max_rec.get("warm_ttft_s", 0.0))
        dram_s = float(max_rec.get("dram_restore_ttft_s", 0.0))
        if warm_s > 0 and cold_s > 0:
            msg = f"    @{max_rec['approx_tokens']} tok: HBM-Hit Speedup={cold_s / warm_s:.2f}x"
            if dram_s > 0:
                msg += f" | DRAM-Restore Speedup={cold_s / dram_s:.2f}x"
            print(msg)

    paradox = data.get("paradox_experiment", {})
    if paradox:
        print("\n=== Live 6-Turn Routing-State Paradox Summary ===")
        summary_ttft = {}
        for pol, trace in paradox.items():
            final_cum = trace[-1]["cum_ttft_s"] if trace else 0.0
            tot_compute = sum(t["total_s"] for t in trace)
            summary_ttft[pol] = final_cum
            print(f"  {pol:30s} -> Cum TTFT: {final_cum:.3f}s | Cum Compute: {tot_compute:.3f}s")

        sr_key = next(
            (k for k in ["StateRoute (DRAM-Offload)", "StateRoute (Sticky-Affinity)"] if k in summary_ttft),
            None,
        )
        if sr_key is not None:
            t_stateroute = max(1e-6, summary_ttft[sr_key])
            if "Stateless-Route (Alternating)" in summary_ttft:
                t_stateless = summary_ttft["Stateless-Route (Alternating)"]
                red = (1.0 - t_stateroute / max(1e-6, t_stateless)) * 100.0
                print(f"\n  Live TTFT Inflation (Stateless vs {sr_key}): {t_stateless / t_stateroute:.2f}x ({red:.1f}% TTFT reduction)")
            if "Cascade-Routing" in summary_ttft:
                t_cascade = summary_ttft["Cascade-Routing"]
                red_c = (1.0 - t_stateroute / max(1e-6, t_cascade)) * 100.0
                print(f"  Live TTFT Inflation (Cascade vs {sr_key}):   {t_cascade / t_stateroute:.2f}x ({red_c:.1f}% TTFT reduction)")


if __name__ == "__main__":
    main()
