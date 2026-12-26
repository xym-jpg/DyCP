# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import random
import unittest

from vllm_ascend.worker.v2.dynamic_cp.layout import build_plan, features, native_peak, validate_plan
from vllm_ascend.worker.v2.dynamic_cp.types import Plan, StepSnapshot


def _step(q, h, width=8):
    return StepSnapshot(1, tuple(map(str, range(len(q)))), q, h, width)


class TestDynamicCPLayout(unittest.TestCase):
    def test_frozen_rows_and_empty_queries(self):
        q, h = [5, 0, 7], [0, 100, 3]
        step = _step(q, h, width=2)
        q[0] = h[2] = 99
        self.assertEqual(step.h, (0, 100, 3))
        # The middle row takes no rotation slot. The two mirrored chunks
        # move together even when the last chunk is short.
        native = build_plan(step, "native")
        self.assertEqual(
            native.chunks_by_rank, (((0, 0, 2), (2, 0, 2), (2, 6, 1)), ((0, 2, 2), (0, 4, 1), (2, 2, 2), (2, 4, 2)))
        )
        rotate = build_plan(step, "rotate")
        self.assertEqual(
            rotate.chunks_by_rank, (((0, 0, 2), (2, 2, 2), (2, 4, 2)), ((0, 2, 2), (0, 4, 1), (2, 0, 2), (2, 6, 1)))
        )

    def test_tail_imbalance(self):
        for q, peak in ((16, 64), (17, 96), (18, 128), (19, 128), (32, 128), (33, 192), (192, 768)):
            with self.subTest(q=q):
                step = _step((q,) * 32, (1024,) * 32)
                native, rotate, rs = (build_plan(step, layout) for layout in ("native", "rotate", "rs"))
                self.assertEqual(native.max_rows, peak)
                self.assertEqual(rotate.rank_real_rows, (4 * q,) * 8)
                self.assertEqual(rs.rank_real_rows, rotate.rank_real_rows)
                self.assertEqual(rs.max_segment_len, q)
                if q == 18:
                    self.assertEqual(native.rank_real_rows, (64,) * 7 + (128,))
                    self.assertEqual([p.padding_rows for p in (native, rotate, rs)], [448, 0, 0])
                    self.assertEqual([p.max_segments for p in (native, rotate, rs)], [64, 36, 4])

    def test_rs_tiebreaks_and_request_order(self):
        step = _step((0, 4, 4, 3, 4, 3, 2), (0, 1, 9, 0, 1, 0, 0), width=2)
        # Row 2 has the longest prefix among the 4-token queries. At equal
        # row loads, the next 4-token job goes to the rank with fewer scans.
        rs = build_plan(step, "rs")
        self.assertEqual(rs.chunks_by_rank, (((2, 0, 4), (3, 0, 3), (5, 0, 3)), ((1, 0, 4), (4, 0, 4), (6, 0, 2))))

    def test_skewed_history_changes_indexer_cost(self):
        step = _step((128,) * 8, (32768,) + (2048,) * 7)
        for layout, scans in (("native", 761_920), ("rs", 4_202_560)):
            per_rank = features(step, build_plan(step, layout), 2048)
            self.assertEqual(max(f.scan_pairs for f in per_rank), scans)
            self.assertEqual({f.sparse_pairs for f in per_rank}, {262_144})

    def test_mixed_queries_cover_every_token_once(self):
        rng = random.Random(124)
        for width in (2, 4, 8, 16):
            for n in (0, 1, 8, 31):
                q = tuple(rng.randrange(96) for _ in range(n))
                h = tuple(rng.choice((0, 23, 8192, 1_048_576)) for _ in range(n))
                step = _step(q, h, width)
                self.assertEqual(native_peak(step), build_plan(step, "native").max_rows)
                visible = [h[i] + j + 1 for i, length in enumerate(q) for j in range(length)]
                for layout in ("native", "rotate", "rs"):
                    with self.subTest(width=width, n=n, layout=layout):
                        plan = build_plan(step, layout)
                        validate_plan(step, plan)
                        counts = features(step, plan, 32)
                        self.assertEqual(sum(f.rows for f in counts), len(visible))
                        self.assertEqual(sum(f.scan_pairs for f in counts), sum(visible))
                        self.assertEqual(sum(f.sparse_pairs for f in counts), sum(min(32, k) for k in visible))

    def test_invalid_segments_are_rejected(self):
        step = _step((4,), (0,), width=2)
        for plan in (
            Plan("native", (((0, 0, 2),), ((0, 1, 2),))),
            Plan("native", (((0, 0, 2),), ())),
            Plan("rs", (((0, 0, 2),), ((0, 2, 2),))),
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate_plan(step, plan)
