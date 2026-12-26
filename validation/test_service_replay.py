"""Synthetic regression data only. Run python -B -m unittest discover -s validation."""

import json
import unittest

from service_replay import MODES, evaluate


def _trace(count=6):
    arrivals = {str(i): i * 100 for i in range(10)}
    records = [{"trace": "sample", "runs": count, "arrivals_us": arrivals}]
    for run in range(count):
        for mode in MODES:
            for request, arrival in arrivals.items():
                records.append(
                    {
                        "trace": "sample",
                        "mode": mode,
                        "run": run,
                        "id": request,
                        "status": "ok",
                        "arrival_us": arrival,
                        "first_us": arrival + int(request) + 1 + 10 * run,
                        "end_us": (1_000_000 if mode == "auto" else 2_000_000) + run * 1000,
                    }
                )
    return records


class TestServiceReplay(unittest.TestCase):
    def test_paired_runs(self):
        records = _trace()
        results = evaluate(map(json.dumps, [records[0], *reversed(records[1:])]))
        self.assertTrue(results["accept"])
        metrics = results["runs"]["auto"][0]
        self.assertEqual([metrics[k] for k in ("qps", "p50_us", "avg_us", "p90_us", "p99_us")], [10, 5, 5.5, 9, 10])
        for control in ("force_native", "force_rotate", "force_rs"):
            pair = results["paired_deltas"][f"auto_minus_{control}"]
            self.assertEqual(pair["qps"]["ci95"][1], 5)
            self.assertEqual(pair["p90_us"]["ci95"], [0, 0])

    def test_uncertainty_and_p90_guard(self):
        result = evaluate(map(json.dumps, _trace(5)))
        self.assertFalse(result["accept"])
        self.assertEqual(result["reason"], "too_few_repetitions")
        for field, value in (("first_us", 1500), ("end_us", 2_005_000)):
            with self.subTest(field=field):
                records = _trace()
                records[-2][field] = value
                result = evaluate(map(json.dumps, records))
                self.assertFalse(result["accept"])
                self.assertEqual(result["reason"], "gain_or_latency_guard_unproven")

    def test_unfinished_requests_remain_visible(self):
        records = _trace()
        del records[-10:]  # A whole run is missing.
        for i, status in enumerate(("timeout", "failed", "unfinished"), 1):
            records[i]["status"] = status
        result = evaluate(map(json.dumps, records))
        self.assertFalse(result["accept"])
        self.assertNotIn("paired_deltas", result)
        self.assertEqual(result["runs"]["auto"][-1], {"outcomes": {"missing": 10}})
        self.assertEqual(
            result["runs"]["force_native"][0]["outcomes"],
            {"missing": 0, "timeout": 1, "failed": 1, "unfinished": 1, "ok": 7},
        )

    def test_mismatches_are_rejected(self):
        for field, value in (
            ("arrival_us", 20),
            ("id", "8"),
            ("trace", "wrong"),
            ("run", True),
            ("first_us", 0),
            ("end_us", None),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                records = _trace()
                records[-1][field] = value
                evaluate(map(json.dumps, records))
        records = _trace()
        with self.assertRaisesRegex(ValueError, "Duplicate request"):
            evaluate(map(json.dumps, [*records, records[-1]]))


if __name__ == "__main__":
    unittest.main()
