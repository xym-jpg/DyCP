"""Evaluate one fixed arrival trace from interleaved, independent service runs.

Run `python validation/service_replay.py results.jsonl`. Exit 0 means the
service gate passed, 1 means retain native, and 2 indicates malformed data.
The first line declares the expected requests and relative arrival times in
integer microseconds. Use opaque IDs bound to the same requests, lengths and
initial cache state in every run. The trace ID identifies that workload.

{"trace":"workload-A","runs":6,"arrivals_us":{"r0":0,"r1":250}}
{"trace":"workload-A","run":0,"mode":"auto","id":"r0","arrival_us":0,"status":"ok","first_us":150,"end_us":800}
{"trace":"workload-A","run":0,"mode":"auto","id":"r1","arrival_us":250,"status":"timeout"}

The example shows the format only. Supply one outcome per request for each
mode (force_native, force_rotate, force_rs, auto) and repetition (0 to runs-1).
The mode labels the configured policy, including any fallback. Times share a
clock relative to the first arrival in that run. Non-ok outcomes use failed,
timeout or unfinished. Any missing or unsuccessful request blocks acceptance.

Intervals use the exact binomial sign test for the median of paired run
differences, with at least 95% coverage for each metric. Six repetitions are
the minimum for finite bounds. The gate checks auto against force_native.
This fixed-trace report does not estimate maximum sustainable arrival rate.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

MODES = ("force_native", "force_rotate", "force_rs", "auto")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _uint(value):
    return type(value) is int and value >= 0


def _runs(lines):
    records = (json.loads(line, object_pairs_hook=_unique) for line in lines)
    header = next(records, None)
    if not isinstance(header, dict) or set(header) != {"trace", "runs", "arrivals_us"}:
        raise ValueError("Expected a trace manifest on the first line")
    trace, count, arrivals = header["trace"], header["runs"], header["arrivals_us"]
    if not isinstance(trace, str) or not trace.strip() or not _uint(count) or count == 0:
        raise ValueError("Invalid trace or repetition count")
    if (
        not isinstance(arrivals, dict)
        or not arrivals
        or any(not key.strip() or not _uint(t) for key, t in arrivals.items())
        or min(arrivals.values()) != 0
    ):
        raise ValueError("Expected request IDs and arrival times starting at zero")

    runs = defaultdict(dict)
    for number, row in enumerate(records, 2):
        if not isinstance(row, dict):
            raise ValueError(f"Invalid record on line {number}")
        mode, run, key = row.get("mode"), row.get("run"), row.get("id")
        arrival, status = row.get("arrival_us"), row.get("status")
        if (
            row.get("trace") != trace
            or mode not in MODES
            or not _uint(run)
            or run >= count
            or not isinstance(key, str)
            or not _uint(arrival)
            or arrival != arrivals.get(key)
            or status not in ("ok", "failed", "timeout", "unfinished")
        ):
            raise ValueError(f"Unmatched workload or invalid status on line {number}")
        if key in runs[mode, run]:
            raise ValueError(f"Duplicate request on line {number}")
        if status == "ok":
            first, end = row.get("first_us"), row.get("end_us")
            if not _uint(first) or not _uint(end) or not arrival <= first <= end or end == arrival:
                raise ValueError(f"Invalid timestamps on line {number}")
        runs[mode, run][key] = row
    return trace, count, len(arrivals), runs


def _metrics(rows, total):
    counts = Counter(row["status"] for row in rows)
    counts["missing"] = total - len(rows)
    result = {"outcomes": dict(counts)}
    if counts["ok"] != total:
        return result  # Do not bias latency and throughput by dropping slow requests.
    ttft = sorted(row["first_us"] - row["arrival_us"] for row in rows)
    result["qps"] = total * 1_000_000 / max(row["end_us"] for row in rows)
    result["avg_us"] = sum(ttft) / total
    for p in (50, 90, 99):
        result[f"p{p}_us"] = ttft[(p * total - 1) // 100]  # nearest rank
    return result


def _interval(deltas):
    """Invert the two-sided sign test, keeping at most 1/40 in each tail."""
    ordered = sorted(deltas)
    n = len(ordered)
    index, tail, term = -1, 0, 1
    while 40 * (tail + term) <= 2**n:
        index += 1
        tail += term
        term = term * (n - index) // (index + 1)
    bounds = [ordered[index], ordered[-1 - index]] if index >= 0 else None
    return {"median": median(ordered), "ci95": bounds}


def evaluate(lines):
    trace, count, total, runs = _runs(lines)
    metrics = {mode: [_metrics(runs[mode, i].values(), total) for i in range(count)] for mode in MODES}
    report = {"trace": trace, "runs": metrics, "accept": False}
    if any("qps" not in row for group in metrics.values() for row in group):
        return {**report, "reason": "failed_or_incomplete"}

    differences = {}
    for baseline in MODES[:-1]:
        differences[f"auto_minus_{baseline}"] = {
            name: _interval([a[name] - b[name] for a, b in zip(metrics["auto"], metrics[baseline])])
            for name in ("qps", "p90_us")
        }
    report["paired_deltas"] = differences
    native = differences["auto_minus_force_native"]
    qps, p90 = native["qps"]["ci95"], native["p90_us"]["ci95"]
    if qps is None:
        report["reason"] = "too_few_repetitions"
    elif qps[0] > 0 and p90[1] <= 0:
        report.update(accept=True, reason="service_gate_passed")
    else:
        report["reason"] = "gain_or_latency_guard_unproven"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    try:
        with args.results.open(encoding="utf-8-sig") as source:
            report = evaluate(source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["accept"] else 1)
