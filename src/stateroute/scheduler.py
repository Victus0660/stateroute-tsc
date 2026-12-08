"""StateRoute-Opt (Lyapunov + Switching-Cost DP) and 7 SOTA baseline orchestrators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

from .models import AgenticWorkflow, KVAction, ModelTier, TenantSLA, WorkflowTurn
from .predictors import OnlineToolLatencyPredictor, StepDifficultyPredictor


@dataclass
class ClusterSnapshot:
    """Instantaneous serving cluster state visible to the orchestrator."""

    tier_concurrency: List[int]     # Active running requests per tier
    tier_queue_wait_s: List[float]  # Estimated queueing delay per tier (s)
    tier_hbm_util: List[float]      # Fraction of KV HBM occupied [0, 1]
    tier_dram_util: List[float]     # Fraction of KV DRAM occupied [0, 1]


@dataclass
class WorkflowState:
    """Online execution state of an active agentic workflow at turn k."""

    elapsed_s: float
    cum_log_quality: float
    prev_tier: Optional[int]
    prev_kv_action: KVAction
    kv_still_resident: bool         # False if involuntarily evicted by HBM/DRAM pressure
    turns_completed: int


@dataclass
class TurnDecision:
    """Orchestrator output for turn k of a workflow."""

    tier_id: int
    kv_action_after: KVAction
    priority_score: float           # Higher = scheduled earlier under contention
    cascaded_from_slm: bool = False # True only for Cascade baseline when SLM escalates


class BaseOrchestrator:
    """Common interface for all orchestrators and baselines."""

    name: str = "Base"

    def __init__(
        self,
        tiers: List[ModelTier],
        tenants: List[TenantSLA],
        diff_predictor: Optional[StepDifficultyPredictor] = None,
        tool_predictor: Optional[OnlineToolLatencyPredictor] = None,
    ) -> None:
        self.tiers = tiers
        self.tenants = {t.tenant_id: t for t in tenants}
        self.diff_predictor = diff_predictor or StepDifficultyPredictor(noise_std=0.04)
        self.tool_predictor = tool_predictor or OnlineToolLatencyPredictor()

    def decide_turn(
        self,
        wf: AgenticWorkflow,
        turn: WorkflowTurn,
        wf_state: WorkflowState,
        cluster: ClusterSnapshot,
    ) -> TurnDecision:
        raise NotImplementedError

    def on_tool_complete(self, tool_type: str, observed_latency_s: float) -> None:
        self.tool_predictor.observe(tool_type, observed_latency_s)

    def end_of_slot_update(
        self,
        slot_id: int,
        tenant_costs: Dict[int, float],
        tenant_viol_rates: Dict[int, float],
    ) -> None:
        """Hook for online dual/Lyapunov virtual queue updates."""
        return


# ---------------------------------------------------------------------------
# 1. Proposed Algorithm: StateRoute-Opt (Lyapunov + Cache-Aware Switching DP)
# ---------------------------------------------------------------------------

@dataclass
class StateRouteConfig:
    """Hyperparameters and ablation switches for StateRoute-Opt."""

    V: float = 15.0                    # Lyapunov utility-vs-queue trade-off parameter
    lambda_cost: float = 1.0           # Cost weight in net utility U(t)
    omega_sla: float = 1.6             # Scaling factor omega_y for SLA virtual queue Y_u(t) (disclosed in paper)
    quality_weight: float = 1.0        # Multiplier on quality-violation risk term (tuned on held-out seed)
    dp_horizon: int = 2                # Lookahead turns H for Switching-Cost DP
    discount: float = 0.85             # Future stage discount factor
    hbm_watermark: float = 0.85        # Above this HBM utilization, forbid new PINs
    dram_watermark: float = 0.90       # Above this DRAM utilization, forbid new OFFs
    # Ablation switches (all True for full StateRoute-Opt)
    enable_cache_aware: bool = True    # Account for cross-tier KV invalidation & cold prefill
    enable_tool_pred: bool = True      # Use online tool-latency predictor for KV lifecycle
    enable_lyapunov: bool = True       # Use Lyapunov virtual queues Z_u(t), Y_u(t)
    enable_dram_offload: bool = True   # Allow Tier-2 CPU DRAM offloading (LMCache)
    enable_slack_prio: bool = True     # Slack-aware priority scheduling


class StateRouteOrchestrator(BaseOrchestrator):
    """StateRoute-Opt: Joint Lyapunov-guided model tiering, KV lifecycle & slack scheduling."""

    def __init__(
        self,
        tiers: List[ModelTier],
        tenants: List[TenantSLA],
        config: Optional[StateRouteConfig] = None,
        diff_predictor: Optional[StepDifficultyPredictor] = None,
        tool_predictor: Optional[OnlineToolLatencyPredictor] = None,
        name: str = "StateRoute",
    ) -> None:
        super().__init__(tiers, tenants, diff_predictor, tool_predictor)
        self.cfg = config or StateRouteConfig()
        self.name = name
        # Lyapunov virtual queues Z_u(t) (budget deficit) and Y_u(t) (SLA violation debt)
        self.Z: Dict[int, float] = {t.tenant_id: 0.0 for t in tenants}
        self.Y: Dict[int, float] = {t.tenant_id: 0.0 for t in tenants}
        self.queue_history: List[Dict[str, float]] = []

    def _feasible_kv_actions(
        self,
        tier_id: int,
        cluster: ClusterSnapshot,
        has_next_turn: bool,
    ) -> List[KVAction]:
        if not has_next_turn:
            return [KVAction.EVICT]
        actions = [KVAction.EVICT]
        if self.cfg.enable_dram_offload and cluster.tier_dram_util[tier_id] < self.cfg.dram_watermark:
            actions.append(KVAction.OFF)
        if cluster.tier_hbm_util[tier_id] < self.cfg.hbm_watermark:
            actions.append(KVAction.PIN)
        return actions

    def _stage_penalty(
        self,
        wf: AgenticWorkflow,
        tier: ModelTier,
        ctx_tokens: int,
        new_tokens: int,
        out_tokens: int,
        est_diff: float,
        prev_tier: Optional[int],
        prev_action: KVAction,
        kv_resident: bool,
        next_action: KVAction,
        est_tool_s: float,
        has_next_turn: bool,
        rem_slack_s: float,
        rem_turns: int,
        cum_log_q: float,
        cluster: ClusterSnapshot,
        phi_u: float,
        psi_u: float,
    ) -> Tuple[float, float, float]:
        """Compute Lyapunov-weighted immediate stage objective, latency, and log-quality."""
        is_hit = (
            self.cfg.enable_cache_aware
            and prev_tier is not None
            and prev_tier == tier.tier_id
            and kv_resident
            and prev_action != KVAction.EVICT
        )
        eff_prev_action = prev_action if is_hit else KVAction.EVICT

        pref_s = tier.prefill_latency(ctx_tokens, new_tokens, is_hit, eff_prev_action)
        dec_s = tier.decode_latency(out_tokens, cluster.tier_concurrency[tier.tier_id])
        wait_s = cluster.tier_queue_wait_s[tier.tier_id]
        step_lat = wait_s + pref_s + dec_s

        # Monetary + memory holding cost
        cost = tier.turn_cost(
            total_ctx=ctx_tokens,
            new_tokens=new_tokens,
            output_tokens=out_tokens,
            is_hit=is_hit,
            prev_action=eff_prev_action,
            next_action=next_action,
            tool_pause_s=est_tool_s,
            has_next_turn=has_next_turn,
        )

        # HBM congestion opportunity surcharge when HBM is getting full
        if has_next_turn and next_action == KVAction.PIN:
            hbm_u = cluster.tier_hbm_util[tier.tier_id]
            if hbm_u > 0.55:
                cong_factor = ((hbm_u - 0.55) / 0.35) ** 2
                cost += 0.0025 * cong_factor * tier.kv_gb(ctx_tokens + out_tokens) * est_tool_s

        # Smooth incremental SLA violation risk (latency slack + quality log-margin)
        # Allocate remaining slack across remaining turns
        per_turn_budget = max(0.30, rem_slack_s / max(1, rem_turns))
        lat_margin = (step_lat - per_turn_budget) / max(0.5, per_turn_budget)
        # Smooth sigmoid latency breach probability contribution
        lat_risk = 1.0 / (1.0 + math.exp(-6.0 * max(-6.0, min(6.0, lat_margin))))

        step_q = tier.step_quality(est_diff)
        step_log_q = math.log(max(1e-6, step_q))
        # Required per-turn quality budget to hit cumulative quality_sla
        target_log_q = math.log(max(1e-6, wf.quality_sla))
        # Allocate remaining quality log-margin across remaining turns (with safety buffer)
        per_turn_q_target = (target_log_q - cum_log_q) / max(1, rem_turns)
        q_deficit = per_turn_q_target - step_log_q
        # Steep barrier: missing cumulative quality forfeits full workflow revenue R_i
        qual_risk = 1.0 / (1.0 + math.exp(-42.0 * max(-4.0, min(4.0, q_deficit + 0.012))))
        qual_risk = min(1.0, self.cfg.quality_weight * qual_risk)

        # Joint SLA risk proxy: latency risk amortized across turns, quality risk weighted directly
        inc_sla_risk = 1.0 - (1.0 - lat_risk / max(1.0, 0.5 * rem_turns)) * (1.0 - qual_risk)

        # Weight immediate cost by shadow budget price phi_u and SLA risk by psi_u
        obj = phi_u * cost + psi_u * inc_sla_risk
        return obj, step_lat, step_log_q

    def decide_turn(
        self,
        wf: AgenticWorkflow,
        turn: WorkflowTurn,
        wf_state: WorkflowState,
        cluster: ClusterSnapshot,
    ) -> TurnDecision:
        u = wf.tenant_id
        Z_u = self.Z[u] if self.cfg.enable_lyapunov else 0.0
        Y_u = self.Y[u] if self.cfg.enable_lyapunov else 0.0

        phi_u = self.cfg.V * self.cfg.lambda_cost + Z_u
        psi_u = self.cfg.V * wf.revenue + self.cfg.omega_sla * Y_u

        est_diff = self.diff_predictor.predict(turn.difficulty)
        has_next = (turn.turn_idx < wf.num_turns - 1)
        if has_next:
            if self.cfg.enable_tool_pred:
                est_tool_s, _ = self.tool_predictor.predict(turn.tool_type, turn.tool_latency_s)
            else:
                est_tool_s = 1.5  # Static oblivious assumption when tool predictor is ablated
        else:
            est_tool_s = 0.0

        # Estimate remaining turns (online conservative estimate bounded by K_max)
        rem_turns = max(1, wf.num_turns - turn.turn_idx)
        rem_tool_est = max(0, rem_turns - 1) * max(0.8, est_tool_s)
        rem_slack_s = wf.deadline_s - wf_state.elapsed_s - rem_tool_est

        # Lookahead Switching-Cost Dynamic Programming (Theorem 3: O(H * M^2))
        # Stage 0 is current turn; Stage 1..H-1 evaluates expected next-turn switching cost
        best_obj = float("inf")
        best_tier = 0
        best_kv = KVAction.EVICT

        est_next_ctx = turn.context_tokens + turn.output_tokens + 750
        est_next_new = turn.output_tokens + 750
        est_next_out = turn.output_tokens
        # Expected difficulty of next turn (prior mean ~ 0.55 with moderate uncertainty)
        est_next_diff = 0.58 if rem_turns > 1 else 0.0

        for m_tier in self.tiers:
            m = m_tier.tier_id
            feas_kv = self._feasible_kv_actions(m, cluster, has_next)
            for kv_act in feas_kv:
                stage0_obj, step_lat, step_log_q = self._stage_penalty(
                    wf=wf,
                    tier=m_tier,
                    ctx_tokens=turn.context_tokens,
                    new_tokens=turn.new_tokens,
                    out_tokens=turn.output_tokens,
                    est_diff=est_diff,
                    prev_tier=wf_state.prev_tier,
                    prev_action=wf_state.prev_kv_action,
                    kv_resident=wf_state.kv_still_resident,
                    next_action=kv_act,
                    est_tool_s=est_tool_s,
                    has_next_turn=has_next,
                    rem_slack_s=rem_slack_s,
                    rem_turns=rem_turns,
                    cum_log_q=wf_state.cum_log_quality,
                    cluster=cluster,
                    phi_u=phi_u,
                    psi_u=psi_u,
                )

                # Lookahead Stage 1 (captures exact switching/recomputation consequence of (m, kv_act))
                future_obj = 0.0
                if has_next and self.cfg.dp_horizon >= 2 and self.cfg.enable_cache_aware:
                    next_best = float("inf")
                    next_rem_slack = rem_slack_s - step_lat
                    for m2_tier in self.tiers:
                        s1_obj, _, _ = self._stage_penalty(
                            wf=wf,
                            tier=m2_tier,
                            ctx_tokens=est_next_ctx,
                            new_tokens=est_next_new,
                            out_tokens=est_next_out,
                            est_diff=est_next_diff,
                            prev_tier=m,
                            prev_action=kv_act,
                            kv_resident=(kv_act != KVAction.EVICT),
                            next_action=KVAction.EVICT,
                            est_tool_s=0.0,
                            has_next_turn=False,
                            rem_slack_s=next_rem_slack,
                            rem_turns=max(1, rem_turns - 1),
                            cum_log_q=wf_state.cum_log_quality + step_log_q,
                            cluster=cluster,
                            phi_u=phi_u,
                            psi_u=psi_u,
                        )
                        if s1_obj < next_best:
                            next_best = s1_obj
                    future_obj = self.cfg.discount * next_best

                total_obj = stage0_obj + future_obj
                if total_obj < best_obj:
                    best_obj = total_obj
                    best_tier = m
                    best_kv = kv_act

        # Slack-aware priority: tighter slack & higher SLA debt Y_u get higher priority
        if self.cfg.enable_slack_prio:
            urgency = 1.0 / max(0.25, rem_slack_s / max(1, rem_turns))
            prio = urgency * (1.0 + 0.5 * Y_u)
        else:
            prio = 1.0

        return TurnDecision(tier_id=best_tier, kv_action_after=best_kv, priority_score=prio)

    def end_of_slot_update(
        self,
        slot_id: int,
        tenant_costs: Dict[int, float],
        tenant_viol_rates: Dict[int, float],
    ) -> None:
        if not self.cfg.enable_lyapunov:
            return
        record: Dict[str, float] = {"slot": float(slot_id)}
        for u, sla in self.tenants.items():
            cost_u = tenant_costs.get(u, 0.0)
            viol_u = tenant_viol_rates.get(u, 0.0)
            self.Z[u] = max(0.0, self.Z[u] + cost_u - sla.budget_per_slot)
            self.Y[u] = max(0.0, self.Y[u] + viol_u - sla.max_violation_rate)
            record[f"Z_{u}"] = self.Z[u]
            record[f"Y_{u}"] = self.Y[u]
        self.queue_history.append(record)


# ---------------------------------------------------------------------------
# 2. Seven SOTA Baselines (Fairly Tuned for IEEE TSC Evaluation)
# ---------------------------------------------------------------------------

class AllSLMOrchestrator(BaseOrchestrator):
    """Baseline 1: Always route to smallest tier (SLM-7B) with prefix pinning."""

    name = "All-SLM"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        has_next = turn.turn_idx < wf.num_turns - 1
        kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[0] < 0.90) else KVAction.EVICT
        return TurnDecision(tier_id=0, kv_action_after=kv, priority_score=1.0)


class AllLLMOrchestrator(BaseOrchestrator):
    """Baseline 2: Always route to largest tier (Large-32B) with SGLang/vLLM prefix caching."""

    name = "All-LLM (PrefixCache)"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        top = len(self.tiers) - 1
        has_next = turn.turn_idx < wf.num_turns - 1
        kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[top] < 0.90) else KVAction.EVICT
        return TurnDecision(tier_id=top, kv_action_after=kv, priority_score=1.0)


class StatelessRouteOrchestrator(BaseOrchestrator):
    """Baseline 3: Stateless difficulty router (RouteLLM / Hybrid-LLM style).

    Picks the cheapest model meeting the per-step quality threshold without
    considering cross-tier KV-cache invalidation or tool-pause memory holding.
    """

    name = "Stateless-Route (RouteLLM)"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        est_diff = self.diff_predictor.predict(turn.difficulty)
        # Per-step quality target derived from workflow quality_sla^(1/K)
        per_step_target = wf.quality_sla ** (1.0 / max(1, wf.num_turns))
        chosen = len(self.tiers) - 1
        for tier in self.tiers:
            if tier.step_quality(est_diff) >= per_step_target:
                chosen = tier.tier_id
                break
        # Stateless serving engines default to aggressive eviction on tool pause or LRU HBM
        has_next = turn.turn_idx < wf.num_turns - 1
        kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[chosen] < 0.85) else KVAction.EVICT
        return TurnDecision(tier_id=chosen, kv_action_after=kv, priority_score=1.0)


class CascadeOrchestrator(BaseOrchestrator):
    """Baseline 4: Model Cascading (tries SLM first, escalates to Large-LLM if confidence low)."""

    name = "Cascade-Routing"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        est_diff = self.diff_predictor.predict(turn.difficulty)
        per_step_target = wf.quality_sla ** (1.0 / max(1, wf.num_turns))
        has_next = turn.turn_idx < wf.num_turns - 1
        if self.tiers[0].step_quality(est_diff) >= per_step_target:
            kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[0] < 0.85) else KVAction.EVICT
            return TurnDecision(tier_id=0, kv_action_after=kv, priority_score=1.0, cascaded_from_slm=False)
        # Escalates to top tier AFTER paying SLM verification latency & cost
        top = len(self.tiers) - 1
        kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[top] < 0.85) else KVAction.EVICT
        return TurnDecision(tier_id=top, kv_action_after=kv, priority_score=1.0, cascaded_from_slm=True)


class ContinuumOrchestrator(BaseOrchestrator):
    """Baseline 5: Single-model adaptive TTL KV pinning during tool pauses (Continuum-style)."""

    name = "Continuum (KV-Pin)"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        # Fair single-model strong binding (Large-32B) with adaptive TTL KV pinning
        tier_id = len(self.tiers) - 1
        has_next = turn.turn_idx < wf.num_turns - 1
        if not has_next:
            return TurnDecision(tier_id=tier_id, kv_action_after=KVAction.EVICT, priority_score=1.0)

        est_tool_s, _ = self.tool_predictor.predict(turn.tool_type, turn.tool_latency_s)
        # Adaptive TTL cost model: pin if short tool pause & HBM available, else evict
        tier = self.tiers[tier_id]
        end_tok = turn.context_tokens + turn.output_tokens
        recomp_cost = tier.cost_pref_per_1k * (end_tok / 1000.0)
        pin_cost = tier.cost_hbm_gb_sec * tier.kv_gb(end_tok) * est_tool_s
        if pin_cost < recomp_cost and est_tool_s <= 2.2 and cluster.tier_hbm_util[tier_id] < 0.85:
            kv = KVAction.PIN
        else:
            kv = KVAction.EVICT
        return TurnDecision(tier_id=tier_id, kv_action_after=kv, priority_score=1.0)


class AgentixOrchestrator(BaseOrchestrator):
    """Baseline 6: Program/Slack-aware single-model scheduling (Agentix-style)."""

    name = "Agentix (DAG-Prio)"

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        tier_id = len(self.tiers) - 1
        has_next = turn.turn_idx < wf.num_turns - 1
        rem_turns = max(1, wf.num_turns - turn.turn_idx)
        rem_slack = wf.deadline_s - wf_state.elapsed_s
        prio = 1.0 / max(0.2, rem_slack / rem_turns)
        kv = KVAction.PIN if (has_next and cluster.tier_hbm_util[tier_id] < 0.88) else KVAction.EVICT
        return TurnDecision(tier_id=tier_id, kv_action_after=kv, priority_score=prio)


class OracleOfflineOrchestrator(BaseOrchestrator):
    """Baseline 7: Offline Oracle with full foresight over exact trajectory (Upper Bound)."""

    name = "Oracle-Offline"

    def __init__(self, tiers: List[ModelTier], tenants: List[TenantSLA]) -> None:
        super().__init__(tiers, tenants, StepDifficultyPredictor(noise_std=0.0), OnlineToolLatencyPredictor(noise_std=0.0))
        self._cached_plans: Dict[int, List[Tuple[int, KVAction]]] = {}

    def _solve_exact_dp(self, wf: AgenticWorkflow, cluster: ClusterSnapshot) -> List[Tuple[int, KVAction]]:
        """Exact backward DP over all turns knowing true d_{i,k} and tau^{tool}_{i,k}."""
        K = wf.num_turns
        M = len(self.tiers)
        actions = [KVAction.PIN, KVAction.OFF, KVAction.EVICT]
        # dp[k][prev_m][prev_a_idx] -> (min_cost, best_m, best_a_idx)
        # Note: incorporates strict quality & latency penalty with exact knowledge
        target_log_q = math.log(max(1e-6, wf.quality_sla))
        per_step_q_floor = target_log_q / K

        # Backward value table over (m, kv_action)
        V_next = [[0.0 for _ in actions] for _ in range(M)]
        policy: List[Dict[Tuple[int, int], Tuple[int, int]]] = [{} for _ in range(K)]
        total_tool_s = sum(t.tool_latency_s for t in wf.turns[:-1])
        per_turn_lat_cap = max(0.5, (wf.deadline_s - total_tool_s) / K)

        for k in range(K - 1, -1, -1):
            t = wf.turns[k]
            has_next = (k < K - 1)
            V_cur = [[float("inf") for _ in actions] for _ in range(M)]
            for pm in range(M):
                for pa_idx, pa in enumerate(actions):
                    best_val = float("inf")
                    best_choice = (M - 1, 2)
                    for m in range(M):
                        tier = self.tiers[m]
                        is_hit = (k > 0 and m == pm and pa != KVAction.EVICT)
                        pref_s = tier.prefill_latency(t.context_tokens, t.new_tokens, is_hit, pa if is_hit else KVAction.EVICT)
                        dec_s = tier.decode_latency(t.output_tokens, cluster.tier_concurrency[m])
                        wait_s = cluster.tier_queue_wait_s[m] * 0.5
                        step_q = tier.step_quality(t.difficulty)
                        q_pen = max(0.0, (per_step_q_floor - math.log(max(1e-6, step_q))) + 0.008) * 1.2
                        lat_pen = max(0.0, (wait_s + pref_s + dec_s) - per_turn_lat_cap * 0.90) * 0.035

                        cand_actions = [0, 1, 2] if has_next else [2]
                        for na_idx in cand_actions:
                            na = actions[na_idx]
                            c = tier.turn_cost(
                                t.context_tokens,
                                t.new_tokens,
                                t.output_tokens,
                                is_hit,
                                pa if is_hit else KVAction.EVICT,
                                na,
                                t.tool_latency_s,
                                has_next,
                            )
                            val = c + q_pen + lat_pen + (V_next[m][na_idx] if has_next else 0.0)
                            if val < best_val:
                                best_val = val
                                best_choice = (m, na_idx)
                    V_cur[pm][pa_idx] = best_val
                    policy[k][(pm, pa_idx)] = best_choice
            V_next = V_cur

        # Forward trace from cold initial state
        plan: List[Tuple[int, KVAction]] = []
        pm, pa_idx = 0, 2
        for k in range(K):
            m, na_idx = policy[k][(pm, pa_idx)]
            plan.append((m, actions[na_idx]))
            pm, pa_idx = m, na_idx
        return plan

    def decide_turn(self, wf, turn, wf_state, cluster) -> TurnDecision:
        if wf.workflow_id not in self._cached_plans:
            self._cached_plans[wf.workflow_id] = self._solve_exact_dp(wf, cluster)
        m, kv = self._cached_plans[wf.workflow_id][turn.turn_idx]
        rem_slack = wf.deadline_s - wf_state.elapsed_s
        prio = 1.0 / max(0.2, rem_slack / max(1, wf.num_turns - turn.turn_idx))
        return TurnDecision(tier_id=m, kv_action_after=kv, priority_score=prio)
