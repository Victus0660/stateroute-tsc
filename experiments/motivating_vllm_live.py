"""Live GPU benchmark script for real vLLM / SGLang + LMCache multi-turn measurements.

Usage (on a multi-GPU server running two vLLM/SGLang OpenAI-compatible instances):
  python experiments/motivating_vllm_live.py \
      --slm-url http://localhost:8001/v1 --slm-model Qwen/Qwen2.5-7B-Instruct \
      --llm-url http://localhost:8002/v1 --llm-model Qwen/Qwen2.5-32B-Instruct-AWQ
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import aiohttp
from stateroute.models import default_model_tiers
from stateroute.scheduler import AllLLMOrchestrator, StateRouteOrchestrator
from stateroute.vllm_gateway import LiveEndpoint, StateRouteLiveGateway


SAMPLE_TOOL_PAYLOAD = (
    "Tool output [db_query_service]: "
    + " ".join(f"record_{i}: status=ACTIVE, latency_ms={12 + (i % 9)}, region=us-east;" for i in range(180))
)


async def run_live_trace(args: argparse.Namespace) -> None:
    tiers = default_model_tiers()
    endpoints = [
        LiveEndpoint(tier_id=0, base_url=args.slm_url, model_name=args.slm_model),
        LiveEndpoint(tier_id=2, base_url=args.llm_url, model_name=args.llm_model),
    ]
    orch = AllLLMOrchestrator(tiers, [])
    gw = StateRouteLiveGateway(endpoints, orch, tiers)

    # Compare 6-turn agentic trajectory under:
    # (1) Warm Same-Tier Affinity (2 -> 2 -> 2 -> 2 -> 2 -> 2)
    # (2) Stateless Alternating Switching (2 -> 0 -> 2 -> 0 -> 2 -> 0)
    schedules = {
        "warm_all_llm": [2, 2, 2, 2, 2, 2],
        "stateless_alternating": [2, 0, 2, 0, 2, 0],
    }

    records = []
    async with aiohttp.ClientSession() as session:
        for mode, tier_seq in schedules.items():
            messages = [
                {"role": "system", "content": "You are an enterprise SRE diagnostic agent using structured tool calls."}
            ]
            for turn_idx, tier_id in enumerate(tier_seq):
                messages.append({
                    "role": "user",
                    "content": f"[Turn {turn_idx + 1}] Analyze the following telemetry batch and propose next step:\n{SAMPLE_TOOL_PAYLOAD}",
                })
                res = await gw.invoke_streaming_turn(session, tier_id, messages, max_tokens=args.max_tokens)
                messages.append({"role": "assistant", "content": f"Step {turn_idx + 1} diagnosis complete. Invoking next tool."})
                res["mode"] = mode
                res["turn"] = turn_idx + 1
                records.append(res)
                print(f"[{mode}] Turn {turn_idx + 1} (tier={tier_id}): TTFT={res['ttft_s']:.3f}s, Total={res['total_s']:.3f}s")
                await asyncio.sleep(args.tool_pause_s)

    out_path = ROOT / "results" / "live_vllm_motivating_trace.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved live trace to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live vLLM/SGLang motivating benchmark for StateRoute")
    parser.add_argument("--slm-url", required=True, help="OpenAI-compatible base URL for SLM")
    parser.add_argument("--slm-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm-url", required=True, help="OpenAI-compatible base URL for Large LLM")
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--tool-pause-s", type=float, default=1.0)
    args = parser.parse_args()
    asyncio.run(run_live_trace(args))


if __name__ == "__main__":
    main()
