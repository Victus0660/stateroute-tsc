"""Trace-calibrated multi-tenant discrete-event simulator for agentic LLM serving."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List
import time
import numpy as np

from .models import (
    AgenticWorkflow,
    KVAction,
    ModelTier,
    TenantSLA,
    TurnResult,
    WorkflowResult,
)
from .scheduler import BaseOrchestrator, ClusterSnapshot, WorkflowState


@dataclass
class SimulationSummary:
    """Aggregated evaluation metrics matching IEEE TSC Section VI criteria."""

    orchestrator_name: str
    num_workflows: int
    sla_attainment_rate: float          # Fraction satisfying BOTH deadline & quality
    latency_sla_rate: float             # Fraction satisfying deadline
    quality_sla_rate: float             # Fraction satisfying quality
    avg_e2e_latency_s: float
    p95_e2e_latency_s: float
    p99_e2e_latency_s: float
    avg_cost_per_wf: float
    cost_per_successful_wf: float
    total_net_utility: float
    kv_hit_rate: float                  # Combined HBM + DRAM prefix hit ratio (turns k >= 1)
    hbm_hit_rate: float
    dram_hit_rate: float
    tier_switch_rate: float             # Fraction of turns k >= 1 switching model tier
    recomp_token_ratio: float           # Extra cold-prefilled tokens / total new tokens
    avg_sched_overhead_ms: float
    budget_compliance_rate: float       # Fraction of tenants meeting time-avg budget \bar{B}_u
    per_tenant_avg_cost: Dict[int, float] = field(default_factory=dict)
    per_tenant_viol_rate: Dict[int, float] = field(default_factory=dict)
    tier_usage_dist: Dict[str, float] = field(default_factory=dict)


class MultiTenantSimulator:
    """Contention- and memory-pressure-aware multi-tenant agentic serving simulator."""

    def __init__(
        self,
        tiers: List[ModelTier],
        tenants: List[TenantSLA],
        slot_duration_s: float = 10.0,
    ) -> None:
        self.tiers = tiers
        self.tenants = {t.tenant_id: t for t in tenants}
        self.slot_duration_s = slot_duration_s

    def run(
        self,
        workflows: List[AgenticWorkflow],
        orchestrator: BaseOrchestrator,
    ) -> tuple[SimulationSummary, List[WorkflowResult]]:
        """Execute all multi-tenant workflows slot-by-slot under `orchestrator`."""
        by_slot: Dict[int, List[AgenticWorkflow]] = defaultdict(list)
        for wf in workflows:
            by_slot[wf.slot_id].append(wf)

        all_results: List[WorkflowResult] = []
        M = len(self.tiers)

        # Running exponentially smoothed cluster load indicators across slots
        tier_active_load = [2.0 for _ in range(M)]
        tier_hbm_gb_used = [0.0 for _ in range(M)]
        tier_dram_gb_used = [0.0 for _ in range(M)]

        tenant_slot_costs: Dict[int, List[float]] = defaultdict(list)
        tenant_slot_viols: Dict[int, List[float]] = defaultdict(list)

        for slot_id in sorted(by_slot.keys()):
            slot_wfs = by_slot[slot_id]
            # Per-slot instantaneous demand accumulators
            slot_tier_tokens = [0.0 for _ in range(M)]
            slot_tier_pinned_gb_s = [0.0 for _ in range(M)]
            slot_tier_off_gb_s = [0.0 for _ in range(M)]
            slot_tier_turns = [0 for _ in range(M)]

            # Initialize per-workflow online execution state
            wf_states: Dict[int, WorkflowState] = {
                wf.workflow_id: WorkflowState(
                    elapsed_s=0.0,
                    cum_log_quality=0.0,
                    prev_tier=None,
                    prev_kv_action=KVAction.EVICT,
                    kv_still_resident=False,
                    turns_completed=0,
                )
                for wf in slot_wfs
            }
            wf_turn_logs: Dict[int, List[TurnResult]] = {wf.workflow_id: [] for wf in slot_wfs}

            max_turns = max(wf.num_turns for wf in slot_wfs)

            # Step through turns synchronously across concurrent workflows in the slot,
            # ordering contending requests by orchestrator's slack priority score.
            for k in range(max_turns):
                active_wfs = [wf for wf in slot_wfs if k < wf.num_turns]
                if not active_wfs:
                    break

                # Build current cluster snapshot
                snapshot = ClusterSnapshot(
                    tier_concurrency=[max(1, int(round(x))) for x in tier_active_load],
                    tier_queue_wait_s=[
                        self._estimate_queue_wait(m, tier_active_load[m], tier_hbm_gb_used[m])
                        for m in range(M)
                    ],
                    tier_hbm_util=[
                        min(1.0, tier_hbm_gb_used[m] / max(1e-6, self.tiers[m].hbm_capacity_gb))
                        for m in range(M)
                    ],
                    tier_dram_util=[
                        min(1.0, tier_dram_gb_used[m] / max(1e-6, self.tiers[m].dram_capacity_gb))
                        for m in range(M)
                    ],
                )

                # Phase A: Make orchestrator decisions & measure control-plane latency
                decisions = []
                for wf in active_wfs:
                    turn = wf.turns[k]
                    st = wf_states[wf.workflow_id]
                    t0 = time.perf_counter()
                    dec = orchestrator.decide_turn(wf, turn, st, snapshot)
                    sched_ms = (time.perf_counter() - t0) * 1000.0
                    decisions.append((wf, turn, dec, sched_ms))

                # Phase B: Sort contending turns by priority_score (highest first) per tier
                decisions.sort(key=lambda x: x[2].priority_score, reverse=True)
                tier_queue_rank = [0 for _ in range(M)]
                tier_batch_count = [0 for _ in range(M)]
                for _, _, dec, _ in decisions:
                    tier_batch_count[dec.tier_id] += 1

                # Phase C: Execute turns with realistic queueing, contention, and HBM pressure
                for wf, turn, dec, sched_ms in decisions:
                    st = wf_states[wf.workflow_id]
                    m = dec.tier_id
                    tier = self.tiers[m]
                    rank = tier_queue_rank[m]
                    tier_queue_rank[m] += 1

                    # Contention-aware concurrency & priority-aware queueing wait
                    eff_conc = max(1, tier_batch_count[m])
                    base_wait = self._estimate_queue_wait(m, float(eff_conc), tier_hbm_gb_used[m])
                    # Higher-priority (lower rank) requests experience substantially less wait
                    rank_frac = rank / max(1.0, float(tier_batch_count[m]))
                    wait_s = base_wait * (0.25 + 1.50 * rank_frac)

                    # Check KV cache hit (accounting for involuntary HBM eviction under overflow)
                    hbm_overflow = tier_hbm_gb_used[m] > tier.hbm_capacity_gb * 0.96
                    kv_survived = st.kv_still_resident and not (
                        st.prev_kv_action == KVAction.PIN and hbm_overflow and rank_frac > 0.5
                    )
                    switched = (st.prev_tier is not None) and (st.prev_tier != m)
                    is_hit = (k > 0) and (not switched) and kv_survived and (st.prev_kv_action != KVAction.EVICT)
                    eff_prev_action = st.prev_kv_action if is_hit else KVAction.EVICT

                    pref_s = tier.prefill_latency(turn.context_tokens, turn.new_tokens, is_hit, eff_prev_action)
                    dec_s = tier.decode_latency(turn.output_tokens, eff_conc)

                    # If Cascade baseline escalated from SLM, add SLM probe latency & cost
                    cascade_extra_s = 0.0
                    cascade_extra_cost = 0.0
                    if dec.cascaded_from_slm and m != 0:
                        slm = self.tiers[0]
                        slm_hit = (k > 0 and st.prev_tier == 0 and st.kv_still_resident)
                        cascade_extra_s = (
                            slm.prefill_latency(turn.context_tokens, turn.new_tokens, slm_hit, st.prev_kv_action if slm_hit else KVAction.EVICT)
                            + slm.decode_latency(min(64, turn.output_tokens), max(1, tier_batch_count[0]))
                        )
                        cascade_extra_cost = slm.turn_cost(
                            turn.context_tokens,
                            turn.new_tokens,
                            min(64, turn.output_tokens),
                            slm_hit,
                            st.prev_kv_action if slm_hit else KVAction.EVICT,
                            KVAction.EVICT,
                            0.0,
                            False,
                        )

                    has_next = (k < wf.num_turns - 1)
                    cost = cascade_extra_cost + tier.turn_cost(
                        total_ctx=turn.context_tokens,
                        new_tokens=turn.new_tokens,
                        output_tokens=turn.output_tokens,
                        is_hit=is_hit,
                        prev_action=eff_prev_action,
                        next_action=dec.kv_action_after,
                        tool_pause_s=turn.tool_latency_s,
                        has_next_turn=has_next,
                    )
                    step_q = tier.step_quality(turn.difficulty)

                    # Update memory footprint accumulators for tool pause
                    end_gb = tier.kv_gb(turn.context_tokens + turn.output_tokens)
                    if has_next and dec.kv_action_after == KVAction.PIN:
                        slot_tier_pinned_gb_s[m] += end_gb * turn.tool_latency_s
                    elif has_next and dec.kv_action_after == KVAction.OFF:
                        slot_tier_off_gb_s[m] += end_gb * turn.tool_latency_s

                    slot_tier_tokens[m] += (turn.new_tokens if is_hit else turn.context_tokens) + turn.output_tokens
                    slot_tier_turns[m] += 1

                    # Advance workflow state
                    st.elapsed_s += wait_s + cascade_extra_s + pref_s + dec_s + turn.tool_latency_s
                    st.cum_log_quality += float(np.log(max(1e-6, step_q)))
                    st.prev_tier = m
                    st.prev_kv_action = dec.kv_action_after
                    st.kv_still_resident = (dec.kv_action_after != KVAction.EVICT)
                    st.turns_completed += 1

                    if has_next:
                        orchestrator.on_tool_complete(turn.tool_type, turn.tool_latency_s)

                    wf_turn_logs[wf.workflow_id].append(
                        TurnResult(
                            turn_idx=k,
                            tier_id=m,
                            kv_action_after=dec.kv_action_after,
                            kv_hit_hbm=(is_hit and eff_prev_action == KVAction.PIN),
                            kv_hit_dram=(is_hit and eff_prev_action == KVAction.OFF),
                            switched_tier=switched,
                            wait_s=wait_s + cascade_extra_s,
                            prefill_s=pref_s,
                            decode_s=dec_s,
                            tool_s=turn.tool_latency_s,
                            cost=cost,
                            step_quality=step_q,
                            sched_overhead_ms=sched_ms,
                        )
                    )

                # Update instantaneous cluster HBM / DRAM / load estimates after turn wave
                for m in range(M):
                    active_gb = tier_batch_count[m] * self.tiers[m].kv_gb(4500)
                    pinned_avg_gb = slot_tier_pinned_gb_s[m] / max(1.0, self.slot_duration_s)
                    off_avg_gb = slot_tier_off_gb_s[m] / max(1.0, self.slot_duration_s)
                    tier_hbm_gb_used[m] = 0.45 * tier_hbm_gb_used[m] + 0.55 * (active_gb + pinned_avg_gb)
                    tier_dram_gb_used[m] = 0.45 * tier_dram_gb_used[m] + 0.55 * off_avg_gb
                    tier_active_load[m] = 0.40 * tier_active_load[m] + 0.60 * float(tier_batch_count[m])

            # Collect end-of-slot results and trigger Lyapunov virtual queue updates
            t_costs: Dict[int, float] = defaultdict(float)
            t_viols: Dict[int, List[float]] = defaultdict(list)

            for wf in slot_wfs:
                st = wf_states[wf.workflow_id]
                logs = wf_turn_logs[wf.workflow_id]
                cum_q = float(np.exp(st.cum_log_quality))
                tot_cost = sum(tr.cost for tr in logs)
                lat_v = st.elapsed_s > wf.deadline_s
                qual_v = cum_q < wf.quality_sla
                sla_v = lat_v or qual_v

                t_costs[wf.tenant_id] += tot_cost
                t_viols[wf.tenant_id].append(1.0 if sla_v else 0.0)

                all_results.append(
                    WorkflowResult(
                        workflow_id=wf.workflow_id,
                        tenant_id=wf.tenant_id,
                        slot_id=slot_id,
                        workload_type=wf.workload_type,
                        e2e_latency_s=st.elapsed_s,
                        deadline_s=wf.deadline_s,
                        cumulative_quality=cum_q,
                        quality_sla=wf.quality_sla,
                        total_cost=tot_cost,
                        revenue=wf.revenue,
                        latency_violated=lat_v,
                        quality_violated=qual_v,
                        sla_violated=sla_v,
                        turn_results=logs,
                    )
                )

            t_viol_rates = {u: (float(np.mean(v)) if v else 0.0) for u, v in t_viols.items()}
            for u in self.tenants:
                tenant_slot_costs[u].append(t_costs.get(u, 0.0))
                tenant_slot_viols[u].append(t_viol_rates.get(u, 0.0))
            orchestrator.end_of_slot_update(slot_id, dict(t_costs), t_viol_rates)

        summary = self._summarize(
            orchestrator.name,
            all_results,
            workflows,
            tenant_slot_costs,
            tenant_slot_viols,
        )
        return summary, all_results

    def _estimate_queue_wait(self, tier_id: int, concurrency: float, hbm_used_gb: float) -> float:
        """M/G/c-inspired contention & HBM-pressure queueing delay model."""
        tier = self.tiers[tier_id]
        util_compute = concurrency / max(1.0, float(tier.rho_star))
        util_hbm = hbm_used_gb / max(1e-6, tier.hbm_capacity_gb)
        eff_util = min(0.96, max(util_compute * 0.72, util_hbm * 0.92))
        if eff_util <= 0.45:
            return 0.02
        return 0.02 + 0.16 * (eff_util / max(0.06, 1.0 - eff_util))

    def _summarize(
        self,
        name: str,
        results: List[WorkflowResult],
        workflows: List[AgenticWorkflow],
        tenant_slot_costs: Dict[int, List[float]],
        tenant_slot_viols: Dict[int, List[float]],
    ) -> SimulationSummary:
        wf_map = {w.workflow_id: w for w in workflows}
        n = max(1, len(results))
        lats = np.array([r.e2e_latency_s for r in results], dtype=float)
        costs = np.array([r.total_cost for r in results], dtype=float)
        sla_ok = np.array([0.0 if r.sla_violated else 1.0 for r in results], dtype=float)
        lat_ok = np.array([0.0 if r.latency_violated else 1.0 for r in results], dtype=float)
        qual_ok = np.array([0.0 if r.quality_violated else 1.0 for r in results], dtype=float)

        total_utility = sum((r.revenue if not r.sla_violated else 0.0) - r.total_cost for r in results)
        succ_count = int(np.sum(sla_ok))
        cost_per_succ = float(np.sum(costs) / max(1, succ_count))

        # Turn-level cache & overhead stats (for k >= 1)
        follow_turns = 0
        hbm_hits = 0
        dram_hits = 0
        switches = 0
        extra_recomp_tok = 0
        total_new_tok = 0
        sched_ms_list: List[float] = []
        tier_counts = defaultdict(int)
        total_turns = 0

        for r in results:
            wf = wf_map[r.workflow_id]
            for tr in r.turn_results:
                total_turns += 1
                tier_counts[self.tiers[tr.tier_id].name] += 1
                sched_ms_list.append(tr.sched_overhead_ms)
                turn_obj = wf.turns[tr.turn_idx]
                if tr.turn_idx > 0:
                    follow_turns += 1
                    total_new_tok += turn_obj.new_tokens
                    if tr.kv_hit_hbm:
                        hbm_hits += 1
                    elif tr.kv_hit_dram:
                        dram_hits += 1
                    else:
                        extra_recomp_tok += max(0, turn_obj.context_tokens - turn_obj.new_tokens)
                    if tr.switched_tier:
                        switches += 1

        per_t_cost = {u: float(np.mean(vals)) for u, vals in tenant_slot_costs.items()}
        per_t_viol = {u: float(np.mean(vals)) for u, vals in tenant_slot_viols.items()}
        budget_ok = sum(
            1 for u, sla in self.tenants.items() if per_t_cost.get(u, 0.0) <= sla.budget_per_slot * 1.05
        )

        return SimulationSummary(
            orchestrator_name=name,
            num_workflows=len(results),
            sla_attainment_rate=float(np.mean(sla_ok)),
            latency_sla_rate=float(np.mean(lat_ok)),
            quality_sla_rate=float(np.mean(qual_ok)),
            avg_e2e_latency_s=float(np.mean(lats)),
            p95_e2e_latency_s=float(np.quantile(lats, 0.95)),
            p99_e2e_latency_s=float(np.quantile(lats, 0.99)),
            avg_cost_per_wf=float(np.mean(costs)),
            cost_per_successful_wf=cost_per_succ,
            total_net_utility=float(total_utility),
            kv_hit_rate=float((hbm_hits + dram_hits) / max(1, follow_turns)),
            hbm_hit_rate=float(hbm_hits / max(1, follow_turns)),
            dram_hit_rate=float(dram_hits / max(1, follow_turns)),
            tier_switch_rate=float(switches / max(1, follow_turns)),
            recomp_token_ratio=float(extra_recomp_tok / max(1, total_new_tok)),
            avg_sched_overhead_ms=float(np.mean(sched_ms_list)) if sched_ms_list else 0.0,
            budget_compliance_rate=float(budget_ok / max(1, len(self.tenants))),
            per_tenant_avg_cost=per_t_cost,
            per_tenant_viol_rate=per_t_viol,
            tier_usage_dist={k: v / max(1, total_turns) for k, v in tier_counts.items()},
        )
