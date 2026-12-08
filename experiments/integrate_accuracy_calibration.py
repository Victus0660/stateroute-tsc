"""Ingest live Colab accuracy calibration (`results/colab_accuracy_results.json`),
fit logistic quality curves q(d, m), and print IEEE TSC summary statistics.

Usage:
  python experiments/integrate_accuracy_calibration.py --input results/colab_accuracy_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit


def logistic_q(d: np.ndarray, cap: float, slope: float, floor: float) -> np.ndarray:
    return floor + (0.995 - floor) / (1.0 + np.exp(slope * (d - cap)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit empirical q(d, m) from Colab accuracy JSON")
    parser.add_argument("--input", default="results/colab_accuracy_results.json")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run StateRoute_Colab_Accuracy_Calibration.ipynb on Colab first.")

    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"=== Empirical Quality Curve Calibration ({data['gpu_name']}, N={data['num_tasks']} tasks) ===")
    print(f"SLM: {data['slm_model']} | LLM: {data['llm_model']}\n")

    for label, key in [("SLM", "slm_summary"), ("LLM", "llm_summary")]:
        s_all = data[key]["all"]
        ds = np.array([s_all[st]["difficulty"] for st in ["easy", "medium", "hard"]], dtype=float)
        accs = np.array([s_all[st]["accuracy"] for st in ["easy", "medium", "hard"]], dtype=float)
        print(f"[{label}] Overall Empirical Accuracy: Easy={accs[0]*100:.1f}%, Med={accs[1]*100:.1f}%, Hard={accs[2]*100:.1f}%")
        for dom in ["gsm8k", "tool_mcp"]:
            sd = data[key][dom]
            print(
                f"    {dom:8s}: Easy={sd['easy']['accuracy']*100:.1f}%, "
                f"Med={sd['medium']['accuracy']*100:.1f}%, Hard={sd['hard']['accuracy']*100:.1f}%"
            )
        try:
            popt, _ = curve_fit(
                logistic_q,
                ds,
                accs,
                p0=[0.55 if label == "SLM" else 0.95, 6.0, max(0.05, float(accs.min()) * 0.5)],
                bounds=([0.05, 0.5, 0.0], [2.0, 20.0, 0.85]),
                maxfev=5000,
            )
            preds = logistic_q(ds, *popt)
            mae = float(np.mean(np.abs(preds - accs)) * 100.0)
            print(f"    Fitted q(d,m): capability={popt[0]:.3f}, slope={popt[1]:.2f}, floor={popt[2]:.3f} (MAE={mae:.2f}%)\n")
        except Exception as exc:
            print(f"    Curve fit skipped ({exc})\n")


if __name__ == "__main__":
    main()
