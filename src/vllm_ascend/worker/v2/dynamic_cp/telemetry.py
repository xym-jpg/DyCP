# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Sample anonymized host plans. Never synchronize a device to collect timing."""

import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from vllm.logger import logger

from .layout import features
from .policy import Decision
from .types import Plan, StepSnapshot


class StreamTimer:
    """Optional rank-zero diagnostics. Never wait for an unfinished event.

    A stream interval is not an end-to-end paired step measurement. It may
    include host gaps and excludes work after the runner returns. Keep it
    out of the policy and of profile training.
    """

    def __init__(self, event_factory: Callable[..., Any], alpha: float, runtime_key: str) -> None:
        self._event = event_factory
        self._alpha = alpha
        self._runtime_key = runtime_key
        self._active: tuple[Any, dict] | None = None
        self._pending: deque[tuple[Any, Any, dict]] = deque()
        self._ema: dict[tuple[str, str], float] = {}

    def start(self, step_id: int, decision: Decision) -> None:
        # A busy device may run many steps behind the host. Drop diagnostics
        # rather than queuing an unbounded number of events.
        if len(self._pending) >= 4:
            return
        start = self._event(enable_timing=True)
        start.record()
        self._active = (
            start,
            {
                "step_id": step_id,
                "runtime_key": self._runtime_key,
                "bucket": decision.bucket,
                "choice": decision.plan.layout,
                "covered": decision.estimate is not None,
            },
        )

    def finish(self, success: bool) -> None:
        active, self._active = self._active, None
        if not success:
            return
        if active is not None:
            start, record = active
            end = self._event(enable_timing=True)
            end.record()
            self._pending.append((start, end, record))
        while self._pending and self._pending[0][1].query():
            start, end, record = self._pending.popleft()
            elapsed = round(start.elapsed_time(end) * 1000)
            record["forward_stream_us"] = elapsed
            # Only calibrated buckets have a bounded, deployment-wide set of
            # keys. Never infer the counterfactual cost of the other layout.
            if record["covered"]:
                key = (record["bucket"], record["choice"])
                previous = self._ema.get(key, elapsed)
                self._ema[key] = previous + self._alpha * (elapsed - previous)
                record["forward_stream_ema_us"] = round(self._ema[key])
            logger.info("dynamic_cp_timing %s", json.dumps(record, separators=(",", ":")))


def log_sample(
    step: StepSnapshot,
    decision: Decision,
    top_k: int,
    runtime_key: str,
    pcp_layout: str,
    mode: str,
    previous: str,
    plan_us: int,
    ema_us: float,
) -> None:
    def describe(plan: Plan) -> dict:
        ranks = features(step, plan, top_k)
        return {
            "layout": plan.layout,
            "rows": plan.rank_real_rows,
            "max_rows": plan.max_rows,
            "segments": [r.segments for r in ranks],
            "segment_lengths_max": [r.max_segment_len for r in ranks],
            "max_segments": plan.max_segments,
            "max_segment_len": plan.max_segment_len,
            "padding": plan.padding_rows,
            "scan_pairs": [r.scan_pairs for r in ranks],
            "sparse_pairs": [r.sparse_pairs for r in ranks],
        }

    assert decision.native is not None  # Sampled plans always materialize the reference.
    record = {
        "step_id": step.step_id,
        "runtime_key": runtime_key,
        "pcp_layout": pcp_layout,
        "bucket": decision.bucket,
        "mode": mode,
        "previous": previous,
        "num_reqs": len(step.q),
        "sum_q": sum(step.q),
        "max_h": max(step.h),
        "q": step.q,
        "h": step.h,
        "native": describe(decision.native),
        "rotated_baseline": describe(decision.rotated_baseline) if decision.rotated_baseline else None,
        "alternative": describe(decision.alternative) if decision.alternative else None,
        "choice": decision.plan.layout,
        "would_choose": decision.would_choose,
        "reason": decision.reason,
        "plan_us": plan_us,
        "plan_ema_us": round(ema_us),
        "estimate": asdict(decision.estimate) if decision.estimate else None,
    }
    logger.info("dynamic_cp %s", json.dumps(record, separators=(",", ":")))
