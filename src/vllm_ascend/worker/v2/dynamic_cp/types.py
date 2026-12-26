# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Immutable, CPU-only inputs and outputs for a single pure-prefill step."""

from dataclasses import dataclass, field
from operator import index

# Final global request row, offset within the scheduled query, real token count.
Chunk = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class StepSnapshot:
    step_id: int
    request_order: tuple[str, ...]
    q: tuple[int, ...]
    h: tuple[int, ...]
    world_size: int

    def __post_init__(self) -> None:
        # Detach from reusable CPU buffers. Python integers also prevent int32
        # overflow when accumulating scan counts for long prefixes.
        object.__setattr__(self, "request_order", tuple(self.request_order))
        object.__setattr__(self, "q", tuple(map(index, self.q)))
        object.__setattr__(self, "h", tuple(map(index, self.h)))
        object.__setattr__(self, "world_size", index(self.world_size))
        if self.world_size <= 0:
            raise ValueError("PCP world size must be positive")
        if len(self.request_order) != len(self.q) or len(self.h) != len(self.q):
            raise ValueError("request_order, q and h must have equal lengths")
        if min(self.q, default=0) < 0 or min(self.h, default=0) < 0:
            raise ValueError("query and history lengths must be non-negative")


@dataclass(frozen=True, slots=True)
class Plan:
    layout: str
    chunks_by_rank: tuple[tuple[Chunk, ...], ...]
    rank_real_rows: tuple[int, ...] = field(init=False)
    max_segment_len: int = field(init=False)

    def __post_init__(self) -> None:
        if not self.chunks_by_rank:
            raise ValueError("a plan needs at least one rank")
        rows = []
        longest = 0
        for chunks in self.chunks_by_rank:
            total = 0
            for _, _, length in chunks:
                total += length
                if length > longest:
                    longest = length
            rows.append(total)
        object.__setattr__(self, "rank_real_rows", tuple(rows))
        object.__setattr__(self, "max_segment_len", longest)

    @property
    def max_rows(self) -> int:
        return max(self.rank_real_rows)

    @property
    def max_segments(self) -> int:
        return max(map(len, self.chunks_by_rank))

    @property
    def padding_rows(self) -> int:
        return len(self.rank_real_rows) * self.max_rows - sum(self.rank_real_rows)


@dataclass(frozen=True, slots=True)
class RankFeatures:
    rows: int
    segments: int
    max_segment_len: int
    scan_pairs: int
    sparse_pairs: int
