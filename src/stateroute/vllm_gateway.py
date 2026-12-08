"""Live async HTTP gateway connecting StateRoute-Opt to real vLLM / SGLang + LMCache servers.

Deploy on any multi-GPU server (e.g., 2x RTX 4090 / 2x A100) serving heterogeneous
open-source models via OpenAI-compatible vLLM/SGLang endpoints with prefix caching
and optional LMCache CPU offloading enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import time
import aiohttp

from .models import KVAction, ModelTier
from .scheduler import BaseOrchestrator, ClusterSnapshot, WorkflowState


@dataclass
class LiveEndpoint:
    """Configuration for a live OpenAI-compatible vLLM / SGLang serving instance."""

    tier_id: int
    base_url: str          # e.g., "http://localhost:8001/v1"
    model_name: str        # e.g., "Qwen/Qwen2.5-7B-Instruct"
    api_key: str = "EMPTY"
    lmcache_admin_url: Optional[str] = None


class StateRouteLiveGateway:
    """Async control-plane gateway measuring real TTFT, TPOT, and end-to-end workflow latency."""

    def __init__(
        self,
        endpoints: List[LiveEndpoint],
        orchestrator: BaseOrchestrator,
        tiers: List[ModelTier],
    ) -> None:
        self.endpoints = {ep.tier_id: ep for ep in endpoints}
        self.orchestrator = orchestrator
        self.tiers = tiers
        self._active_counts: Dict[int, int] = {ep.tier_id: 0 for ep in endpoints}

    async def invoke_streaming_turn(
        self,
        session: aiohttp.ClientSession,
        tier_id: int,
        messages: List[Dict[str, str]],
        max_tokens: int = 192,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Send a streaming chat completion request and measure exact TTFT and total latency."""
        ep = self.endpoints[tier_id]
        url = f"{ep.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {ep.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": ep.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        self._active_counts[tier_id] += 1
        t_start = time.perf_counter()
        ttft_s: Optional[float] = None
        output_chunks: List[str] = []

        try:
            async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                resp.raise_for_status()
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t_start
                    output_chunks.append(data_str)
        finally:
            self._active_counts[tier_id] = max(0, self._active_counts[tier_id] - 1)

        total_s = time.perf_counter() - t_start
        return {
            "tier_id": tier_id,
            "model": ep.model_name,
            "ttft_s": ttft_s if ttft_s is not None else total_s,
            "total_s": total_s,
            "decode_s": max(0.0, total_s - (ttft_s or total_s)),
            "num_chunks": len(output_chunks),
        }

    async def send_kv_lifecycle_hint(
        self,
        session: aiohttp.ClientSession,
        tier_id: int,
        session_key: str,
        action: KVAction,
        ttl_s: float,
    ) -> None:
        """Issue optional KV-pin / CPU-offload / evict hint to an LMCache/vLLM sidecar."""
        ep = self.endpoints[tier_id]
        if not ep.lmcache_admin_url:
            return
        hint_payload = {
            "session_key": session_key,
            "action": action.value,
            "ttl_seconds": ttl_s,
        }
        try:
            async with session.post(
                f"{ep.lmcache_admin_url.rstrip('/')}/kv/lifecycle",
                json=hint_payload,
                timeout=aiohttp.ClientTimeout(total=1.0),
            ):
                pass
        except Exception:
            # Non-fatal when running against vanilla vLLM without LMCache control hook
            return

    def current_snapshot(self) -> ClusterSnapshot:
        m = len(self.tiers)
        return ClusterSnapshot(
            tier_concurrency=[self._active_counts.get(i, 0) for i in range(m)],
            tier_queue_wait_s=[0.02 * self._active_counts.get(i, 0) for i in range(m)],
            tier_hbm_util=[min(0.95, 0.12 * self._active_counts.get(i, 0)) for i in range(m)],
            tier_dram_util=[0.10 for _ in range(m)],
        )
