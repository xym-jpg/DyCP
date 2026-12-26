# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Host-only PCP layout generation for DCP=1, pure-prefill batches."""

from itertools import accumulate
from operator import index

from .types import Chunk, Plan, RankFeatures, StepSnapshot


def _scan_pairs(length: int, history: int) -> int:
    """Number of visible causal pairs, including the token itself."""
    return length * history + length * (length + 1) // 2


def native_peak(step: StepSnapshot) -> int:
    """Get the native row bound in O(requests + ranks) without building chunks."""
    count = 2 * step.world_size
    # Each query adds 'size' to a prefix of the unfolded chunk positions,
    # followed by at most one shorter chunk. Accumulate their differences
    # before folding the second half back onto the first.
    changes = [0] * (count + 1)
    for q in step.q:
        if q:
            size = (q + count - 1) // count
            full, rest = divmod(q, size)
            changes[0] += size
            changes[full] -= size - rest
            if rest:
                changes[full + 1] -= rest
    rows = list(accumulate(changes))
    return max(rows[r] + rows[count - 1 - r] for r in range(step.world_size))


def _request_shards(step: StepSnapshot, ranks: list[list[Chunk]]) -> None:
    # Uncalibrated LPT: prioritize Q, then full indexer scans. Equal jobs
    # follow global row order and equal loads go to the lowest rank.
    jobs = [(-q, -_scan_pairs(q, step.h[row]), row) for row, q in enumerate(step.q) if q]
    jobs.sort()
    loads = [(0, 0)] * step.world_size
    for neg_q, neg_scan, row in jobs:
        owner = min(range(step.world_size), key=loads.__getitem__)
        rows, scans = loads[owner]
        loads[owner] = (rows - neg_q, scans - neg_scan)
        ranks[owner].append((row, 0, -neg_q))
    for chunks in ranks:
        chunks.sort()


def build_plan(step: StepSnapshot, layout: str) -> Plan:
    """Materialize rank chunks once, in request and within-query order."""
    width = step.world_size
    ranks: list[list[Chunk]] = [[] for _ in range(width)]
    if layout == "rs":
        _request_shards(step, ranks)
    elif layout in ("native", "rotate"):
        num_chunks = 2 * width
        shift = 0
        for row, q in enumerate(step.q):
            if not q:
                continue
            size = (q + num_chunks - 1) // num_chunks
            # Fold the second half back onto the first. Both halves of a
            # mirrored pair move together and keep their original offsets.
            for part, offset in enumerate(range(0, q, size)):
                virtual = part if part < width else num_chunks - 1 - part
                rank = (virtual + shift) % width
                length = size if offset + size <= q else q - offset
                ranks[rank].append((row, offset, length))
            if layout == "rotate":
                shift += 1
    else:
        raise ValueError(f"unknown PCP layout: {layout!r}")
    return Plan(layout, tuple(tuple(chunks) for chunks in ranks))


def features(step: StepSnapshot, plan: Plan, top_k: int) -> tuple[RankFeatures, ...]:
    """Count full scans and top-k selected pairs separately for each rank."""
    top_k = index(top_k)
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    result = []
    for rows, chunks in zip(plan.rank_real_rows, plan.chunks_by_rank):
        scans = selected = longest = 0
        for row, offset, length in chunks:
            history = step.h[row] + offset
            pairs = _scan_pairs(length, history)
            scans += pairs
            if history >= top_k:
                selected += length * top_k
            elif history + length <= top_k:
                selected += pairs
            else:
                # The last 'excess' query rows lose 1, 2, ... visible
                # positions to the top-k cap.
                excess = history + length - top_k
                selected += pairs - excess * (excess + 1) // 2
            if length > longest:
                longest = length
        result.append(RankFeatures(rows, len(chunks), longest, scans, selected))
    return tuple(result)


def validate_plan(step: StepSnapshot, plan: Plan) -> None:
    """Check exact query coverage and owner semantics in debug/replay runs."""
    if len(plan.chunks_by_rank) != step.world_size:
        raise ValueError("PCP plan has the wrong number of ranks")
    ends = [0] * len(step.q)
    for row, offset, length in sorted(chunk for chunks in plan.chunks_by_rank for chunk in chunks):
        if not 0 <= row < len(step.q) or offset != ends[row] or length <= 0:
            raise ValueError("invalid, overlapping or non-contiguous PCP chunk")
        if plan.layout == "rs" and length != step.q[row]:
            raise ValueError("RS must assign an entire query to one owner")
        ends[row] += length
    if tuple(ends) != step.q:
        raise ValueError("PCP chunks do not cover the scheduled queries")
