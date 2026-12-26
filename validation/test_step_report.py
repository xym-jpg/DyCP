"""Synthetic samples for the rank-zero log reader."""

import json
import unittest

from step_report import summarize


def _line(step, choice, reason, **extra):
    sample = dict(
        step_id=step,
        mode="auto",
        runtime_key="chip",
        choice=choice,
        reason=reason,
        plan_us=10 * step,
        native={"layout": "native", "padding": 448},
        alternative={"layout": "rs", "padding": 0},
    )
    sample.update(extra)
    return f"[rank 0] dynamic_cp {json.dumps(sample)} (server)\n"


class TestStepReport(unittest.TestCase):
    def test_consecutive_choices_only(self):
        rows = [
            _line(1, "rs", "saving"),
            'dynamic_cp_timing {"step_id": 1}',
            _line(2, "native", "margin", rotated_baseline={"layout": "rotate", "padding": 8}),
            _line(5, "rs", "saving"),
            _line(6, "native", "no_profile", alternative=None),
        ]
        report = summarize(rows)
        self.assertEqual(report["invalid_samples"], 0)
        (group,) = report["groups"]
        self.assertEqual((group["samples"], group["adjacent_pairs"], group["switches"]), (4, 2, 2))
        self.assertEqual(group["choice_rates"]["rs"], 0.5)
        self.assertEqual(group["fallback_rate"], 0.25)
        self.assertEqual(group["plan_us"], {"samples": 4, "mean": 35, "p90": 60, "max": 60})
        self.assertEqual(group["padding_rows"]["native_minus_rs"]["samples"], 3)
        self.assertEqual(group["padding_rows"]["rotate_minus_rs"]["mean"], 8)

    def test_group_isolation_and_failures(self):
        report = summarize(
            [
                _line(1, "native", "rank_rows", mode="force_rs"),
                _line(2, "rs", "force_rs", mode="force_rs", runtime_key="other"),
                _line(3, "native", "saving", mode="shadow", would_choose="rs"),
                "dynamic_cp {truncated",
            ]
        )
        self.assertEqual(report["invalid_samples"], 1)
        self.assertEqual([g["fallback_rate"] for g in report["groups"]], [1, 0, 0])
        self.assertEqual(sum(g["adjacent_pairs"] for g in report["groups"]), 0)
        self.assertEqual(report["groups"][-1]["choices"], {"native": 1})


if __name__ == "__main__":
    unittest.main()
