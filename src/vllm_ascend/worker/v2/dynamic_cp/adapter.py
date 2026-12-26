# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bind exactly one host-side decision to the MRV2 dispatch/partition pair."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .calibration import Profile
from .config import DynamicCPConfig
from .layout import validate_plan
from .policy import Capacity, decide
from .telemetry import StreamTimer, log_sample
from .types import Plan, StepSnapshot


@dataclass(frozen=True, slots=True)
class Pending:
    step: StepSnapshot
    plan: Plan
    state_slots: tuple[int, ...]


def _pure_prefill(state) -> bool:
    if state is None or not state.has_prefill or not len(state.req_ids):
        return False
    q = state.num_scheduled_tokens
    history = state.num_computed_prefill_tokens_np
    shape = (len(state.req_ids),)
    mask = state.prefill_runs_as_decode_np
    drafts = state.num_draft_tokens_np
    return (
        q.shape == history.shape == state.is_prefilling_np.shape == state.prefill_len_np.shape == shape
        and state.idx_mapping_np.shape == shape
        and np.all(q > 1)
        and np.all(state.is_prefilling_np)
        and (mask is None or (mask.shape == shape and not np.any(mask)))
        and (drafts is None or (drafts.shape == shape and not np.any(drafts)))
        and np.all(history >= 0)
        and np.all(q <= state.prefill_len_np - history)
        and state.num_tokens == q.sum()
    )


class DynamicCP:
    """MRV2 calls dispatch and partition serially on the runner's host thread.

    No plan survives partition. In-flight forwards retain their normal PCP
    metadata, never a reference to mutable request-state arrays.
    """

    def __init__(
        self,
        config: DynamicCPConfig,
        capacity: Capacity,
        runtime_key: str,
        top_k: int,
        rank: int,
        profile: Profile | None = None,
        agree: Callable[[bytes], bool] | None = None,
        timer: StreamTimer | None = None,
    ) -> None:
        self.config = config
        self.capacity = capacity
        self.runtime_key = runtime_key
        self.top_k = top_k
        self.rank = rank
        self.profile = profile
        self._agree = agree
        self._timer = timer
        self._partitioned = False
        self.step_id = 0
        self.previous = "native"
        self.pending: Pending | None = None
        self._eligible = 0
        self._ema_us = 0.0

    def prepare(self, state, world_size: int) -> None:
        self.pending = None
        self._partitioned = False
        self.step_id += 1
        decision = None
        step = None
        sampled = False
        if _pure_prefill(state):
            self._eligible += 1
            sampled = self._eligible % self.config.sample_every_steps == 0
            # No crossover can be learned without paired measurements. Avoid
            # materializing layouts on the native control and cold-auto paths.
            native_only = self.config.mode == "force_native" or (self.config.mode == "auto" and not self.profile)
            if native_only and not sampled and not self.config.verify_plan:
                return
            start = perf_counter_ns()
            step = StepSnapshot(
                self.step_id,
                tuple(state.req_ids),
                tuple(state.num_scheduled_tokens),
                tuple(state.num_computed_prefill_tokens_np),
                world_size,
            )
            decision = decide(
                step,
                self.config,
                self.capacity,
                self.top_k,
                self.profile,
                self.previous,
                observe=sampled or self.config.verify_plan,
            )
            if decision is None:
                return
            if decision.plan.layout != "native":
                self.pending = Pending(step, decision.plan, tuple(map(int, state.idx_mapping_np)))
            if self.rank == 0:
                elapsed = (perf_counter_ns() - start) // 1000
                alpha = self.config.ema_alpha
                self._ema_us = elapsed if not self._ema_us else self._ema_us + alpha * (elapsed - self._ema_us)
                if sampled:
                    log_sample(
                        step,
                        decision,
                        self.top_k,
                        self.runtime_key,
                        self.config.pcp_layout,
                        self.config.mode,
                        self.previous,
                        elapsed,
                        self._ema_us,
                    )
        if self.config.verify_plan:
            # The same collective for all ranks, including an empty/native
            # decision. Local state slots are not global request identities.
            signature = (self.step_id, self.runtime_key, self.previous, step, decision.plan if decision else None)
            digest = hashlib.sha256(repr(signature).encode()).digest()
            if self._agree is None or not self._agree(digest):
                self.pending = None
                raise RuntimeError("Dynamic PCP plans differ across ranks before dispatch")
            if step is not None and decision is not None:
                validate_plan(step, decision.plan)
        if self._timer is not None and decision is not None and sampled:
            self._timer.start(self.step_id, decision)

    def finish_step(self, success: bool) -> None:
        # An early return before partition must not publish a timing or let
        # an abandoned decision override the next step's chunks.
        self.pending = None
        if self._timer is not None:
            self._timer.finish(success and self._partitioned)
        self._partitioned = False

    def validate_dispatch(self, q: np.ndarray, prefill: np.ndarray) -> int:
        assert self.pending is not None
        step = self.pending.step
        valid = (
            self.step_id == step.step_id and np.array_equal(q, step.q) and prefill.shape == q.shape and np.all(prefill)
        )
        if not self._valid_on_all_ranks(bool(valid)):
            self.pending = None
            raise RuntimeError("Dynamic PCP dispatch differs from the frozen step")
        return self.pending.plan.max_rows

    def _valid_on_all_ranks(self, valid: bool) -> bool:
        if self.config.verify_plan:
            # All ranks have already agreed on the same non-native plan. A
            # single stale input must stop its peers before they touch KV.
            assert self._agree is not None
            return self._agree(bytes([valid])) and valid
        return valid

    def validate_partition(self, batch, width: int, eager: bool) -> None:
        if self.pending is None:
            return
        frozen = self.pending
        step = frozen.step
        mask = batch.prefill_runs_as_decode_np
        shape = (len(step.q),)
        invalid = (
            not eager
            or width != frozen.plan.max_rows
            or self.step_id != step.step_id
            or batch.num_reqs != len(step.q)
            or tuple(batch.req_ids) != step.request_order
            or batch.num_draft_tokens
            or not batch.has_prefill
            or batch.is_prefilling_np.shape != shape
            or not np.all(batch.is_prefilling_np)
            or (mask is not None and (mask.shape != shape or np.any(mask)))
            or not np.array_equal(batch.num_scheduled_tokens, step.q)
            or not np.array_equal(batch.num_computed_tokens_np, step.h)
            or not np.array_equal(batch.num_computed_prefill_tokens_np, step.h)
            or not np.array_equal(batch.idx_mapping_np, frozen.state_slots)
            or batch.query_start_loc_np.shape != (len(step.q) + 1,)
            or batch.query_start_loc_np[0] != 0
            or not np.array_equal(np.diff(batch.query_start_loc_np), step.q)
            or batch.num_tokens != sum(step.q)
        )
        if not self._valid_on_all_ranks(not invalid):
            raise RuntimeError("Dynamic PCP batch differs from the plan committed at dispatch")

    def finish_partition(self, success: bool) -> None:
        self._partitioned = success
        self.previous = self.pending.plan.layout if success and self.pending is not None else "native"
        self.pending = None
