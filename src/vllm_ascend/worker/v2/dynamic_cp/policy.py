# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pure CPU choice of a single layout for an already scheduled prefill step."""

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction

from .calibration import Estimate, Profile
from .config import DynamicCPConfig
from .layout import build_plan, features, native_peak
from .types import Plan, StepSnapshot


@dataclass(frozen=True, slots=True)
class Capacity:
    max_rows: int
    max_segments: int
    max_gather_rows: int
    max_segment_len: int
    max_global_rows: int | None = None

    def rejection(self, candidate: Plan, native_rows: int, limit: int | None) -> str | None:
        if not all(candidate.rank_real_rows):
            return "empty_rank"
        if candidate.max_rows > min(native_rows, self.max_rows, limit or self.max_rows):
            return "rank_rows"
        if self.max_global_rows is not None and sum(candidate.rank_real_rows) > self.max_global_rows:
            return "global_rows"
        if candidate.max_segments > self.max_segments:
            return "block_table_rows"
        if candidate.max_rows * len(candidate.rank_real_rows) > self.max_gather_rows:
            return "gather_rows"
        if candidate.max_segment_len > self.max_segment_len:
            return "segment_length"
        return None


@dataclass(frozen=True, slots=True)
class Decision:
    plan: Plan
    native: Plan | None
    alternative: Plan | None
    reason: str
    bucket: str
    estimate: Estimate | None = None
    rotated_baseline: Plan | None = None
    would_choose: str | None = None


def bucket_key(step: StepSnapshot, previous: str) -> str:
    # Exact shape buckets deliberately do not extrapolate from one balanced
    # trace to a different history distribution. The allocator and top-k are
    # versioned in the runtime key. No request identifier enters the table.
    shape = json.dumps((step.q, step.h), separators=(",", ":")).encode()
    return previous + "-" + hashlib.sha256(shape).hexdigest()


def _benefits_from_rotation(step: StepSnapshot, native: Plan, rotate: Plan, top_k: int) -> bool:
    if rotate.max_rows >= native.max_rows or rotate.max_segments > native.max_segments:
        return False
    if len(set(step.h)) == 1 and len(set(step.q)) == 1:
        return True
    # With different histories a narrower rank may still scan more keys.
    before = features(step, native, top_k)
    after = features(step, rotate, top_k)
    return max(r.scan_pairs for r in after) <= max(r.scan_pairs for r in before) and max(
        r.sparse_pairs for r in after
    ) <= max(r.sparse_pairs for r in before)


def decide(
    step: StepSnapshot,
    config: DynamicCPConfig,
    capacity: Capacity,
    top_k: int,
    profile: Profile | None,
    previous: str,
    *,
    observe: bool = True,
) -> Decision | None:
    """Return None for an unsampled, known-native step to skip layout construction."""
    mode = config.mode
    bucket = bucket_key(step, previous) if observe or mode == "auto" else ""
    estimate = profile.lookup(bucket) if profile and mode in ("shadow", "auto") else None
    use_rs = False
    if estimate is not None:
        # Measurements include transitions. A tie stays on the PCP baseline.
        threshold = Fraction(str(config.min_saving_ratio))
        use_rs = (
            estimate.delta_us - estimate.error_us
        ) * threshold.denominator > estimate.native_us * threshold.numerator
    if mode == "auto" and not observe and (estimate is None or (not use_rs and config.pcp_layout == "native")):
        return None

    # On a production RS hit the native layout is needed only as a capacity
    # bound. The parent manager constructs native chunks itself on fallback.
    if not observe and (mode == "force_rs" or (mode == "auto" and config.pcp_layout == "native")):
        rs = build_plan(step, "rs")
        if capacity.rejection(rs, native_peak(step), config.max_rank_rows):
            return None
        return Decision(rs, None, rs, "saving" if use_rs else mode, bucket, estimate)

    native = build_plan(step, "native")
    if mode in ("off", "force_native"):
        return Decision(native, native, None, mode, bucket)
    if mode == "auto" and profile is None:
        return Decision(native, native, None, "no_profile", bucket)

    rotate = None
    if mode == "force_rotate" or (mode in ("auto", "shadow") and config.pcp_layout == "rotate"):
        rotate = build_plan(step, "rotate")
        reason = capacity.rejection(rotate, native.max_rows, config.max_rank_rows)
        if reason or not _benefits_from_rotation(step, native, rotate, top_k):
            return Decision(native, native, rotate, reason or "no_rotation_gain", bucket)
        if mode == "force_rotate":
            return Decision(rotate, native, rotate, mode, bucket)

    rs = build_plan(step, "rs")
    reason = capacity.rejection(rs, native.max_rows, config.max_rank_rows)
    if reason:
        return Decision(native, native, rs, reason, bucket, rotated_baseline=rotate)
    if mode == "force_rs":
        return Decision(rs, native, rs, mode, bucket)

    if estimate is None:
        return Decision(native, native, rs, "uncovered" if profile else "no_profile", bucket, rotated_baseline=rotate)

    selected = rs if use_rs else (rotate or native)
    plan = native if mode == "shadow" else selected
    return Decision(plan, native, rs, "saving" if use_rs else "margin", bucket, estimate, rotate, selected.layout)
