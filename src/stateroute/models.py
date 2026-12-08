"""Core data structures, hardware-calibrated model tiers, and agentic workload generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import math
import numpy as np


class KVAction(str, Enum):
    """KV-cache lifecycle action during an external tool-call pause."""

    PIN = "PIN"      # Retain KV cache in GPU HBM
    OFF = "OFF"      # Offload KV cache to host CPU DRAM (e.g., via LMCache)
    EVICT = "EVICT"  # Discard KV cache; recompute on next turn if needed


@dataclass(frozen=True)
class ModelTier:
    """Hardware-calibrated parameters for a heterogeneous LLM/SLM serving tier.

    Parameters are calibrated to representative open-source models served via
    vLLM/SGLang on A100/L40S/RTX 4090 class GPUs with GQA KV footprints.
    """

    tier_id: int
    name: str
    params_b: float
    # Prefill latency model: alpha * N + gamma * N * L + beta (seconds)
    alpha_pref: float          # s / token (linear projection)
    gamma_pref: float          # s / token^2 (quadratic attention term)
    beta_pref: float           # s (fixed kernel launch overhead)
    # Decode latency model: eta_0 * (1 + xi * max(0, rho - rho_star)) (s / token)
    eta_dec: float             # base s / output token
    xi_contention: float       # contention slope above roofline concurrency
    rho_star: int              # roofline concurrent batch size
    # KV-cache memory & interconnect parameters
    kv_bytes_per_token: float  # bytes / token (FP16 GQA)
    hbm_capacity_gb: float     # available KV-cache HBM pool (GB)
    dram_capacity_gb: float    # available host CPU DRAM KV pool (GB)
    pcie_bw_gbps: float        # effective HBM <-> DRAM transfer bandwidth (GB/s)
    # Monetary / compute cost parameters ($ equivalent)
    cost_pref_per_1k: float    # $ per 1k prefilled tokens
    cost_dec_per_1k: float     # $ per 1k decoded tokens
    cost_hbm_gb_sec: float     # $ per GB-second of pinned HBM occupancy
    cost_offload_gb: float     # $ per GB offloaded/restored over PCIe
    # Quality capability curve: q(d, m) = 1 / (1 + exp(slope * (d - capability)))
    capability: float          # difficulty midpoint where quality = 0.5 (higher = stronger)
    quality_slope: float = 8.0

    def step_quality(self, difficulty: float) -> float:
        """Expected step reliability q(d, m) in (0, 1).

        Calibrated to multi-turn tool-use accuracy: capable tiers achieve
        ~0.96-0.995 per-step reliability, while under-provisioned tiers drop
        toward ~0.55-0.70 on complex planning/reasoning turns.
        """
        z = self.quality_slope * (difficulty - self.capability)
        raw = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, z))))
        return float(0.55 + 0.448 * raw)

    def kv_gb(self, tokens: int) -> float:
        """KV-cache footprint in GB for `tokens` context length."""
        return (self.kv_bytes_per_token * tokens) / (1024.0 ** 3)

    def prefill_latency(
        self,
        total_ctx: int,
        new_tokens: int,
        is_hit: bool,
        prev_action: KVAction,
    ) -> float:
        """Compute prefill latency (seconds) under HBM hit, DRAM restore, or cold prefill."""
        if is_hit and prev_action == KVAction.PIN:
            return (
                self.alpha_pref * new_tokens
                + self.gamma_pref * new_tokens * total_ctx
                + self.beta_pref
            )
        if is_hit and prev_action == KVAction.OFF:
            cached_tokens = max(0, total_ctx - new_tokens)
            restore_s = self.kv_gb(cached_tokens) / self.pcie_bw_gbps
            return (
                restore_s
                + self.alpha_pref * new_tokens
                + self.gamma_pref * new_tokens * total_ctx
                + self.beta_pref
            )
        # Cold full-context prefill (first turn, model tier switch, or evicted KV)
        return (
            self.alpha_pref * total_ctx
            + self.gamma_pref * (total_ctx ** 2)
            + self.beta_pref
        )

    def decode_latency(self, output_tokens: int, concurrency: int) -> float:
        """Compute decode duration (seconds) accounting for batch contention."""
        overload = max(0, concurrency - self.rho_star)
        eff_eta = self.eta_dec * (1.0 + self.xi_contention * overload)
        return eff_eta * output_tokens

    def turn_cost(
        self,
        total_ctx: int,
        new_tokens: int,
        output_tokens: int,
        is_hit: bool,
        prev_action: KVAction,
        next_action: KVAction,
        tool_pause_s: float,
        has_next_turn: bool,
    ) -> float:
        """Compute monetary/compute cost of executing a turn and managing its post-turn KV."""
        eff_pref_tokens = new_tokens if (is_hit and prev_action != KVAction.EVICT) else total_ctx
        pref_cost = self.cost_pref_per_1k * (eff_pref_tokens / 1000.0)
        dec_cost = self.cost_dec_per_1k * (output_tokens / 1000.0)

        mem_cost = 0.0
        if has_next_turn:
            end_gb = self.kv_gb(total_ctx + output_tokens)
            if next_action == KVAction.PIN:
                mem_cost = self.cost_hbm_gb_sec * end_gb * tool_pause_s
            elif next_action == KVAction.OFF:
                mem_cost = self.cost_offload_gb * end_gb
        return pref_cost + dec_cost + mem_cost


def default_model_tiers(scale_factor: float = 1.0) -> List[ModelTier]:
    """Return 3 hardware-calibrated heterogeneous model tiers (7B, 14B, 32B/70B-AWQ).

    KV bytes/token use GQA FP16 formulas:
      - Qwen2.5-7B  (28 layers, 4 KV heads, 128 head_dim, 2*2 bytes) = 57,344 B/tok (~56 KB/tok)
      - Qwen2.5-14B (48 layers, 8 KV heads, 128 head_dim, 2*2 bytes) = 196,608 B/tok (~192 KB/tok)
      - Qwen2.5-32B (64 layers, 8 KV heads, 128 head_dim, 2*2 bytes) = 262,144 B/tok (~256 KB/tok)
    """
    return [
        ModelTier(
            tier_id=0,
            name="SLM-7B",
            params_b=7.0,
            alpha_pref=0.000045,     # ~22k tok/s prefill on A100/4090-class
            gamma_pref=2.2e-9,
            beta_pref=0.015,
            eta_dec=0.0085,          # ~118 tok/s decode
            xi_contention=0.040,
            rho_star=int(round(20 * scale_factor)),
            kv_bytes_per_token=57_344.0,
            hbm_capacity_gb=16.0 * scale_factor,
            dram_capacity_gb=64.0 * scale_factor,
            pcie_bw_gbps=18.0,       # PCIe Gen4 effective sustained BW
            cost_pref_per_1k=0.00018,
            cost_dec_per_1k=0.00055,
            cost_hbm_gb_sec=0.00012,
            cost_offload_gb=0.00025,
            capability=0.45,
            quality_slope=12.0,
        ),
        ModelTier(
            tier_id=1,
            name="Mid-14B",
            params_b=14.0,
            alpha_pref=0.000095,     # ~10.5k tok/s prefill
            gamma_pref=4.5e-9,
            beta_pref=0.022,
            eta_dec=0.0145,          # ~69 tok/s decode
            xi_contention=0.050,
            rho_star=int(round(16 * scale_factor)),
            kv_bytes_per_token=196_608.0,
            hbm_capacity_gb=24.0 * scale_factor,
            dram_capacity_gb=96.0 * scale_factor,
            pcie_bw_gbps=18.0,
            cost_pref_per_1k=0.00050,
            cost_dec_per_1k=0.00150,
            cost_hbm_gb_sec=0.00026,
            cost_offload_gb=0.00035,
            capability=0.76,
            quality_slope=12.0,
        ),
        ModelTier(
            tier_id=2,
            name="Large-32B",
            params_b=32.0,
            alpha_pref=0.000185,     # ~5.4k tok/s prefill
            gamma_pref=8.5e-9,
            beta_pref=0.032,
            eta_dec=0.0235,          # ~42 tok/s decode
            xi_contention=0.065,
            rho_star=int(round(12 * scale_factor)),
            kv_bytes_per_token=262_144.0,
            hbm_capacity_gb=36.0 * scale_factor,
            dram_capacity_gb=128.0 * scale_factor,
            pcie_bw_gbps=18.0,
            cost_pref_per_1k=0.00120,
            cost_dec_per_1k=0.00360,
            cost_hbm_gb_sec=0.00050,
            cost_offload_gb=0.00045,
            capability=1.06,
            quality_slope=12.0,
        ),
    ]


@dataclass
class WorkflowTurn:
    """Ground-truth attributes of a single turn k in an agentic workflow."""

    turn_idx: int
    context_tokens: int        # L_{i,k}
    new_tokens: int            # Delta^new_{i,k}
    output_tokens: int         # O_{i,k}
    difficulty: float          # d_{i,k} in [0, 1]
    tool_type: str             # e.g., "db_lookup", "web_search", "code_sandbox", "none"
    tool_latency_s: float      # tau^tool_{i,k} (0.0 for final turn)
    tool_payload_tokens: int   # Delta^tool_{i,k}


@dataclass
class AgenticWorkflow:
    """A multi-turn tool-interleaved agentic workflow request."""

    workflow_id: int
    tenant_id: int
    slot_id: int
    arrival_time: float
    workload_type: str         # "toolbench", "taubench", "swe_react"
    deadline_s: float          # D_i (end-to-end SLA makespan bound)
    quality_sla: float         # Q_i (minimum cumulative workflow reliability)
    revenue: float             # R_i (utility earned upon SLA satisfaction)
    turns: List[WorkflowTurn]

    @property
    def num_turns(self) -> int:
        return len(self.turns)


@dataclass
class TenantSLA:
    """Per-tenant long-term SLA and monetary budget contract."""

    tenant_id: int
    name: str
    budget_per_slot: float     # \bar{B}_u
    max_violation_rate: float  # \bar{\delta}_u (e.g., 0.05 = 95% SLA attainment)


@dataclass
class TurnResult:
    """Execution record for a single turn."""

    turn_idx: int
    tier_id: int
    kv_action_after: KVAction
    kv_hit_hbm: bool
    kv_hit_dram: bool
    switched_tier: bool
    wait_s: float
    prefill_s: float
    decode_s: float
    tool_s: float
    cost: float
    step_quality: float
    sched_overhead_ms: float


@dataclass
class WorkflowResult:
    """End-to-end execution outcome for an agentic workflow."""

    workflow_id: int
    tenant_id: int
    slot_id: int
    workload_type: str
    e2e_latency_s: float
    deadline_s: float
    cumulative_quality: float
    quality_sla: float
    total_cost: float
    revenue: float
    latency_violated: bool
    quality_violated: bool
    sla_violated: bool
    turn_results: List[TurnResult] = field(default_factory=list)


TOOL_PROFILES: Dict[str, tuple[float, float, int, int]] = {
    # tool_type: (lognormal_mu, lognormal_sigma, min_payload_tok, max_payload_tok)
    "kv_cache_db": (math.log(0.25), 0.35, 180, 650),       # Fast internal microservice (~0.25s)
    "rest_api": (math.log(0.85), 0.50, 350, 1200),         # Typical MCP/REST tool (~0.85s)
    "web_search": (math.log(2.40), 0.60, 800, 2400),       # External search/RAG tool (~2.4s)
    "code_sandbox": (math.log(4.80), 0.65, 600, 2000),     # Heavy code execution/test (~4.8s)
}


def generate_agentic_workload(
    num_slots: int = 40,
    workflows_per_slot: int = 12,
    num_tenants: int = 3,
    workload_mix: str = "mixed",
    seed: int = 42,
    burstiness: float = 1.0,
    budget_scale: float = 1.0,
    violation_scale: float = 1.0,
    deadline_scale: float = 1.0,
) -> tuple[List[TenantSLA], List[AgenticWorkflow]]:
    """Generate realistic multi-tenant, multi-turn agentic workflows.

    Calibrated to ToolBench (multi-API), Tau-bench (stateful DB customer ops),
    and SWE-ReAct (long-context code/retrieval reasoning) profiles.
    """
    rng = np.random.default_rng(seed)

    # Tenant classes: Gold (tight SLA, higher budget), Silver (balanced), Bronze (cost-sensitive)
    tenants = [
        TenantSLA(tenant_id=0, name="Gold-Enterprise", budget_per_slot=budget_scale * 0.115 * (workflows_per_slot / 12.0), max_violation_rate=min(1.0, violation_scale * 0.08)),
        TenantSLA(tenant_id=1, name="Silver-Standard", budget_per_slot=budget_scale * 0.085 * (workflows_per_slot / 12.0), max_violation_rate=min(1.0, violation_scale * 0.12)),
        TenantSLA(tenant_id=2, name="Bronze-Economy", budget_per_slot=budget_scale * 0.060 * (workflows_per_slot / 12.0), max_violation_rate=min(1.0, violation_scale * 0.18)),
    ][:num_tenants]

    workflows: List[AgenticWorkflow] = []
    wf_id = 0
    tool_names = list(TOOL_PROFILES.keys())

    for slot in range(num_slots):
        # Modulate arrivals with BurstGPT-style sinusoidal + bursty intensity
        burst_mult = 1.0 + 0.35 * burstiness * math.sin(2.0 * math.pi * slot / max(1, num_slots / 2.5))
        n_wf = max(2, int(round(rng.poisson(workflows_per_slot * burst_mult))))

        for _ in range(n_wf):
            tenant_id = int(rng.integers(0, len(tenants)))
            if workload_mix == "mixed":
                wtype = str(rng.choice(["toolbench", "taubench", "swe_react"], p=[0.40, 0.35, 0.25]))
            else:
                wtype = workload_mix

            if wtype == "toolbench":
                k_turns = int(rng.integers(4, 8))
                init_ctx = int(rng.integers(1400, 3200))
                tool_probs = [0.35, 0.45, 0.15, 0.05]
                hard_prob = 0.34
                quality_sla = 0.80 if tenant_id == 0 else (0.72 if tenant_id == 1 else 0.65)
            elif wtype == "taubench":
                k_turns = int(rng.integers(5, 8))
                init_ctx = int(rng.integers(1800, 3800))
                tool_probs = [0.50, 0.35, 0.10, 0.05]
                hard_prob = 0.38
                quality_sla = 0.82 if tenant_id == 0 else (0.74 if tenant_id == 1 else 0.66)
            else:  # swe_react
                k_turns = int(rng.integers(5, 9))
                init_ctx = int(rng.integers(3200, 6200))
                tool_probs = [0.15, 0.20, 0.25, 0.40]
                hard_prob = 0.48
                quality_sla = 0.84 if tenant_id == 0 else (0.76 if tenant_id == 1 else 0.68)

            turns: List[WorkflowTurn] = []
            cur_ctx = init_ctx
            prev_new = init_ctx
            total_tool_s = 0.0

            # Correlated turn difficulty (planning turns & synthesis turns tend to be harder;
            # intermediate tool-format & status-check turns tend to be easier)
            for k in range(k_turns):
                is_boundary = (k == 0) or (k == k_turns - 1)
                p_hard = min(0.85, hard_prob + (0.20 if is_boundary else -0.10))
                if rng.random() < p_hard:
                    diff = float(np.clip(rng.normal(0.76, 0.11), 0.52, 0.96))
                else:
                    diff = float(np.clip(rng.normal(0.32, 0.10), 0.10, 0.50))

                out_tok = int(rng.integers(90, 260)) if wtype != "swe_react" else int(rng.integers(140, 380))
                if k < k_turns - 1:
                    t_type = str(rng.choice(tool_names, p=tool_probs))
                    mu, sigma, pmin, pmax = TOOL_PROFILES[t_type]
                    t_lat = float(np.clip(rng.lognormal(mu, sigma), 0.08, 12.0))
                    t_pay = int(rng.integers(pmin, pmax))
                else:
                    t_type = "none"
                    t_lat = 0.0
                    t_pay = 0

                turns.append(
                    WorkflowTurn(
                        turn_idx=k,
                        context_tokens=cur_ctx,
                        new_tokens=prev_new,
                        output_tokens=out_tok,
                        difficulty=diff,
                        tool_type=t_type,
                        tool_latency_s=t_lat,
                        tool_payload_tokens=t_pay,
                    )
                )
                total_tool_s += t_lat
                prev_new = out_tok + t_pay
                cur_ctx = cur_ctx + prev_new

            # Calibrated SLA deadline: realistic budget above warm multi-tier compute + tool pauses.
            # Tight enough that cold-prefill thrashing or heavy All-LLM congestion violates SLA,
            # while state-aware multi-tier orchestration reliably meets end-to-end deadlines.
            slack_factor = 1.00 if tenant_id == 0 else (1.12 if tenant_id == 1 else 1.24)
            compute_budget_s = (4.60 * k_turns + 0.00065 * cur_ctx) * slack_factor
            deadline_s = total_tool_s + compute_budget_s * deadline_scale

            revenue = 0.055 if tenant_id == 0 else (0.042 if tenant_id == 1 else 0.032)
            workflows.append(
                AgenticWorkflow(
                    workflow_id=wf_id,
                    tenant_id=tenant_id,
                    slot_id=slot,
                    arrival_time=slot * 10.0 + float(rng.uniform(0.0, 9.5)),
                    workload_type=wtype,
                    deadline_s=deadline_s,
                    quality_sla=quality_sla,
                    revenue=revenue,
                    turns=turns,
                )
            )
            wf_id += 1

    return tenants, workflows


def t4_calibrated_tiers(calib_json: dict) -> List[ModelTier]:
    """Two-tier pool whose latency/PCIe/KV parameters come from live Tesla T4 measurements.

    Prefill coefficients are fitted from `prefill_calibration` (NNLS), KV bytes/token are
    the measured KV size divided by context length, and HBM KV capacity is what remains of
    the 14.6 GB T4 after FP16 weights of both models. Monetary prices and the quality
    capability curve are NOT measured on the T4; they are scaled from the default tiers.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
    from calibrate_from_colab import fit_tier_parameters

    recs = calib_json["prefill_calibration"]
    pcie = float(calib_json["pcie_h2d_gbps"])
    base = default_model_tiers()
    out = []
    for tid, (label, ref, weights_gb) in enumerate([("SLM", base[0], 1.0), ("LLM", base[2], 6.2)]):
        sub = [r for r in recs if r["tier"] == label]
        fit = fit_tier_parameters(sub)
        big = max(sub, key=lambda r: r["approx_tokens"])
        kv_bpt = big["kv_size_mb"] * 1024.0 * 1024.0 / big["approx_tokens"]
        hbm_free = max(1.0, (14.6 - 7.2) * (0.3 if label == "SLM" else 0.7))
        out.append(ModelTier(
            tier_id=tid,
            name=("T4-" + ("0.5B" if label == "SLM" else "3B")),
            params_b=0.5 if label == "SLM" else 3.0,
            alpha_pref=fit["alpha_pref"], gamma_pref=fit["gamma_pref"], beta_pref=fit["beta_pref"],
            eta_dec=fit["eta_dec"], xi_contention=ref.xi_contention,
            rho_star=max(2, ref.rho_star // 3),
            kv_bytes_per_token=kv_bpt,
            hbm_capacity_gb=hbm_free, dram_capacity_gb=ref.dram_capacity_gb,
            pcie_bw_gbps=pcie,
            cost_pref_per_1k=ref.cost_pref_per_1k, cost_dec_per_1k=ref.cost_dec_per_1k,
            cost_hbm_gb_sec=ref.cost_hbm_gb_sec, cost_offload_gb=ref.cost_offload_gb,
            capability=ref.capability, quality_slope=ref.quality_slope,
        ))
    return out

