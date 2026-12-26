# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from vllm_ascend.worker.v2.dynamic_cp.calibration import Estimate, calibrate, load_profile


def _pairs(bucket="balanced"):
    row = dict(runtime_key="runtime-A", pcp_layout="native", bucket=bucket, p90_guard_passed=True)
    train = [(900, 10), (900, 35), (1000, 100), (1100, 15), (1100, 90)]
    pairs = [dict(row, split="train", native_us=n, rs_us=n - d) for n, d in train]
    return pairs + [dict(row, split="validation", native_us=1000, rs_us=1000 - d) for d in [35] * 8 + [30, -12]]


class TestDynamicCPCalibration(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "profile.json"

    def load(self, table):
        self.path.write_text(json.dumps(table), encoding="utf-8")
        return load_profile(str(self.path), "runtime-A", "native")

    def test_paired_median_held_out_p90_and_strict_replay(self):
        table, report = calibrate(map(json.dumps, _pairs()))
        profile = self.load(table)
        # Median of the differences is 35. Subtracting the two medians gives 100.
        self.assertEqual(profile.lookup("balanced"), Estimate(1000, 35, 5, 5))
        replay = report["validation_replay"]
        self.assertEqual(replay["0%"], {"rs_selected": 10, "mischoices": 1, "loss_us": 12, "forgone_us": 0})
        self.assertEqual(replay["1%"], replay["0%"])
        self.assertEqual(replay["3%"], {"rs_selected": 0, "mischoices": 0, "loss_us": 0, "forgone_us": 310})
        self.assertEqual(self.load(dict(reversed(table.items()))).digest, profile.digest)
        table["buckets"]["balanced"]["error_us"] += 1
        self.assertNotEqual(self.load(table).digest, profile.digest)

    def test_exclude_whole_bucket_on_guard_failure_or_insufficient_data(self):
        risky = _pairs("risk")
        risky[-1]["p90_guard_passed"] = False
        rows = _pairs() + risky + _pairs("few_train")[1:] + _pairs("few_validation")[:-1]
        table, report = calibrate(map(json.dumps, rows))
        self.assertEqual(report["excluded_buckets"], 3)
        self.assertEqual(list(table["buckets"]), ["balanced"])
        self.assertIsNone(self.load(table).lookup("risk"))

    def test_reject_mixed_or_invalid_pairs(self):
        for override in ({"runtime_key": "runtime-B"}, {"pcp_layout": "rotate"}, {"rs_us": True}, {"native_us": 0}):
            rows = _pairs()
            rows[-1].update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                calibrate(map(json.dumps, rows))

    def test_reject_stale_or_unsafe_tables(self):
        table, _ = calibrate(map(json.dumps, _pairs()))
        for override in ({"version": 2}, {"runtime_key": "runtime-B"}, {"pcp_layout": "rotate"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.load(table | override)
        row = table["buckets"]["balanced"]
        for override in (
            {"p90_guard_passed": False},
            {"samples": 4},
            {"validation_samples": 9},
            {"delta_us": 1000},
            {"error_us": -1},
            {"error_us": False},
            {"native_us": 1000.0},
            {"unexpected": 1},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.load(table | {"buckets": {"balanced": row | override}})
        self.path.write_text('{"version":1,' + json.dumps(table)[1:], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_profile(str(self.path), "runtime-A", "native")
