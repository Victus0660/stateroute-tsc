"""Lightweight online predictors for step difficulty and external tool latency."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict
import numpy as np


class OnlineToolLatencyPredictor:
    """Online per-tool-type EWMA + conformal upper-quantile latency estimator.

    Learns tool execution time distributions online without offline profiling,
    supporting bounded estimation noise injection for Theorem 4 sensitivity tests.
    """

    def __init__(
        self,
        ewma_alpha: float = 0.25,
        window_size: int = 50,
        noise_std: float = 0.0,
        seed: int = 101,
    ) -> None:
        self.ewma_alpha = ewma_alpha
        self.window_size = window_size
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)
        self._ewma: Dict[str, float] = {}
        self._history: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
        self._default_priors: Dict[str, float] = {
            "kv_cache_db": 0.35,
            "rest_api": 1.00,
            "web_search": 2.50,
            "code_sandbox": 4.50,
            "none": 0.0,
        }

    def predict(self, tool_type: str, true_latency: float | None = None) -> tuple[float, float]:
        """Return (predicted_mean_s, predicted_p80_s) for a tool invocation."""
        if tool_type == "none":
            return 0.0, 0.0

        base_mean = self._ewma.get(tool_type, self._default_priors.get(tool_type, 1.5))
        hist = self._history[tool_type]
        if len(hist) >= 5:
            p80 = float(np.quantile(hist, 0.80))
        else:
            p80 = base_mean * 1.45

        if self.noise_std > 0.0:
            # Multiplicative/additive bounded estimation perturbation for robustness tests
            factor = float(np.clip(1.0 + self._rng.normal(0.0, self.noise_std), 0.25, 2.5))
            base_mean = max(0.05, base_mean * factor)
            p80 = max(base_mean, p80 * factor)
        return base_mean, p80

    def observe(self, tool_type: str, observed_latency_s: float) -> None:
        """Update online statistics once a tool call finishes."""
        if tool_type == "none":
            return
        if tool_type not in self._ewma:
            self._ewma[tool_type] = observed_latency_s
        else:
            self._ewma[tool_type] = (
                self.ewma_alpha * observed_latency_s
                + (1.0 - self.ewma_alpha) * self._ewma[tool_type]
            )
        self._history[tool_type].append(observed_latency_s)


class StepDifficultyPredictor:
    """Lightweight step-difficulty estimator (simulating distilled DeBERTa/RoBERTa router).

    Supports controllable estimation error epsilon_d to validate Theorem 4.
    """

    def __init__(self, noise_std: float = 0.04, seed: int = 202) -> None:
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)

    def predict(self, true_difficulty: float) -> float:
        if self.noise_std <= 0.0:
            return true_difficulty
        err = float(self._rng.normal(0.0, self.noise_std))
        return float(np.clip(true_difficulty + err, 0.05, 0.99))
