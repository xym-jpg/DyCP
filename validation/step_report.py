"""Summarize sampled rank-zero decisions from one runner log.

Run `python validation/step_report.py server.log`. Only "dynamic_cp { ... }"
records contribute. Rates describe sampled eligible plans, not all forwards.
Fallback means a forced layout was unavailable, or auto reverted to native
for a missing estimate or safety guard. Choosing the baseline on margin and
running shadow on native are intentional. Positive padding differences mean
the second layout needs fewer rows. Candidate counts exclude missing plans.
Switches require adjacent step IDs in the same group in log order.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def _sample(record):
    mode, runtime = record["mode"], record["runtime_key"]
    step, choice, reason = record["step_id"], record["choice"], record["reason"]
    elapsed = record["plan_us"]
    if (
        not all(isinstance(x, str) and x for x in (mode, runtime, reason))
        or choice not in ("native", "rotate", "rs")
        or type(step) is not int
        or step < 1
        or type(elapsed) is not int
        or elapsed < 0
    ):
        raise ValueError("Invalid plan fields")
    padding = {}
    for plan in (record["native"], record.get("rotated_baseline"), record.get("alternative")):
        if plan is not None:
            layout, rows = plan["layout"], plan["padding"]
            if layout not in ("native", "rotate", "rs") or type(rows) is not int or rows < 0:
                raise ValueError("Invalid padding")
            padding[layout] = rows
    if "native" not in padding or choice not in padding:
        raise ValueError("Missing selected or reference layout")
    return (mode, runtime), step, choice, reason, elapsed, padding


def _summary(values):
    ordered = sorted(values)
    n = len(ordered)
    return {"samples": n, "mean": mean(ordered), "p90": ordered[n - n // 10 - 1], "max": ordered[-1]}


def summarize(lines):
    decoder = json.JSONDecoder()
    marker = re.compile(r"\bdynamic_cp\s+(?=\{)")
    groups = defaultdict(list)
    invalid = 0
    previous = {}
    for line in lines:
        match = marker.search(line)
        if match is None:
            continue
        try:
            record, _ = decoder.raw_decode(line, match.end())
            key, step, choice, reason, elapsed, padding = _sample(record)
        except (KeyError, TypeError, ValueError):
            invalid += 1
            previous.clear()
            continue
        adjacent = key in previous and previous[key][0] == step - 1
        switched = adjacent and previous[key][1] != choice
        groups[key].append((choice, reason, elapsed, padding, adjacent, switched))
        previous[key] = step, choice

    results = []
    for (mode, runtime), samples in sorted(groups.items()):
        choices = Counter()
        reasons = Counter()
        costs = []
        savings = defaultdict(list)
        fallbacks = pairs = switches = 0
        for choice, reason, elapsed, padding, adjacent, switched in samples:
            choices[choice] += 1
            reasons[reason] += 1
            costs.append(elapsed)
            pairs += adjacent
            switches += switched
            if mode.startswith("force_"):
                fallbacks += choice != mode.removeprefix("force_")
            elif mode == "auto":
                fallbacks += choice == "native" and reason != "margin"
            for a, b in (("native", "rotate"), ("native", "rs"), ("rotate", "rs")):
                if a in padding and b in padding:
                    savings[f"{a}_minus_{b}"].append(padding[a] - padding[b])
        n = len(samples)
        results.append(
            {
                "mode": mode,
                "runtime_key": runtime,
                "samples": n,
                "choices": dict(choices),
                "choice_rates": {layout: choices[layout] / n for layout in ("native", "rotate", "rs")},
                "fallbacks": fallbacks,
                "fallback_rate": fallbacks / n,
                "reasons": dict(reasons),
                "adjacent_pairs": pairs,
                "switches": switches,
                "plan_us": _summary(costs),
                "padding_rows": {name: _summary(rows) for name, rows in savings.items()},
            }
        )
    return {"scope": "sampled_plans", "invalid_samples": invalid, "groups": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8-sig") as source:
        report = summarize(source)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["groups"] and not report["invalid_samples"] else 1)
