# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build and load paired whole-step timings for synchronous dynamic PCP.

Use python -I calibration.py pairs.jsonl profile.json so that the sibling
types.py does not shadow the Python standard library. Each JSON line pairs
two runs from independently restored but equivalent snapshots, including the
transition from the bucket's previous layout. The native_us column measures
the configured PCP baseline, even for rotate.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median_high, median_low
from types import MappingProxyType

_VERSION = 1
_MIN_TRAIN = 5
_MIN_VALIDATION = 10
_PAIR_KEYS = {"runtime_key", "pcp_layout", "bucket", "native_us", "rs_us", "split", "p90_guard_passed"}
_BUCKET_KEYS = {"native_us", "delta_us", "error_us", "samples", "validation_samples", "p90_guard_passed"}


@dataclass(frozen=True)
class Estimate:
    native_us: int
    delta_us: int
    error_us: int
    samples: int


@dataclass(frozen=True)
class Profile:
    digest: str
    estimates: Mapping[str, Estimate]

    def lookup(self, bucket: str) -> Estimate | None:
        return self.estimates.get(bucket)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate dynamic CP JSON key")
    return data


def _read_object(text: str, keys: set[str]) -> dict:
    try:
        data = json.loads(text, object_pairs_hook=_unique_object)
    except RecursionError as exc:
        raise ValueError("Dynamic CP JSON nesting too deep") from exc
    if not isinstance(data, dict) or data.keys() != keys:
        raise ValueError(f"Expected dynamic CP keys {sorted(keys)}")
    return data


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: object, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def load_profile(path: str, runtime_key: str, pcp_layout: str) -> Profile:
    """Validate once at startup. Any error invalidates the entire table."""
    raw = _read_object(Path(path).read_text(encoding="utf-8"), {"version", "runtime_key", "pcp_layout", "buckets"})
    if type(raw["version"]) is not int or raw["version"] != _VERSION:
        raise ValueError("Unsupported dynamic CP profile version")
    if not _name(runtime_key) or raw["runtime_key"] != runtime_key:
        raise ValueError("Dynamic CP runtime mismatch")
    if pcp_layout not in ("native", "rotate") or raw["pcp_layout"] != pcp_layout:
        raise ValueError("Dynamic CP baseline mismatch")
    if not isinstance(raw["buckets"], dict):
        raise ValueError("Expected a dictionary of dynamic CP buckets")

    estimates = {}
    for bucket, row in raw["buckets"].items():
        if not _name(bucket) or not isinstance(row, dict) or row.keys() != _BUCKET_KEYS:
            raise ValueError("Invalid dynamic CP bucket")
        if (
            row["p90_guard_passed"] is not True
            or not _integer(row["samples"], _MIN_TRAIN)
            or not _integer(row["validation_samples"], _MIN_VALIDATION)
            or not _integer(row["native_us"], 1)
            or not _integer(row["error_us"], 0)
            or type(row["delta_us"]) is not int
            or row["delta_us"] >= row["native_us"]
        ):
            raise ValueError(f"Unsafe or invalid dynamic CP estimate for {bucket!r}")
        estimates[bucket] = Estimate(row["native_us"], row["delta_us"], row["error_us"], row["samples"])
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    return Profile(hashlib.sha256(canonical).hexdigest(), MappingProxyType(estimates))


def _estimate(train: list[tuple[int, int]], validation: list[tuple[int, int]]) -> Estimate:
    # Round ties conservatively, including when measured RS savings are negative.
    native_us = median_high(native for native, _ in train)
    delta_us = median_low(delta for _, delta in train)
    errors = sorted(abs(delta - delta_us) for _, delta in validation)
    # Nearest-rank P90, without interpolation or floating-point rounding.
    p90 = errors[len(errors) - len(errors) // 10 - 1]
    return Estimate(native_us, delta_us, p90, len(train))


def _replay(validation: dict[str, list[tuple[int, int]]], buckets: dict, percent: int) -> dict:
    selected = mistakes = lost = forgone = 0
    for bucket, pairs in validation.items():
        row = buckets.get(bucket)
        if row and 100 * (row["delta_us"] - row["error_us"]) > percent * row["native_us"]:
            selected += len(pairs)
            mistakes += sum(delta < 0 for _, delta in pairs)
            lost += sum(max(0, -delta) for _, delta in pairs)
        else:
            # Count missed gains even when the bucket failed the safety guard.
            forgone += sum(max(0, delta) for _, delta in pairs)
    return {"rs_selected": selected, "mischoices": mistakes, "loss_us": lost, "forgone_us": forgone}


def calibrate(lines: Iterable[str]) -> tuple[dict, dict]:
    """Return a versioned table and replay on the error-validation split."""
    train: dict[str, list[tuple[int, int]]] = defaultdict(list)
    validation: dict[str, list[tuple[int, int]]] = defaultdict(list)
    unsafe: set[str] = set()
    runtime_key = pcp_layout = ""
    for number, line in enumerate(lines, 1):
        row = _read_object(line, _PAIR_KEYS)
        if number == 1:
            runtime_key, pcp_layout = row["runtime_key"], row["pcp_layout"]
        bucket = row["bucket"]
        if (
            not _name(runtime_key)
            or row["runtime_key"] != runtime_key
            or pcp_layout not in ("native", "rotate")
            or row["pcp_layout"] != pcp_layout
            or not _name(bucket)
            or row["split"] not in ("train", "validation")
            or type(row["p90_guard_passed"]) is not bool
            or not _integer(row["native_us"], 1)
            or not _integer(row["rs_us"], 1)
        ):
            raise ValueError(f"Invalid or mismatched timing pair on line {number}")
        if not row["p90_guard_passed"]:
            unsafe.add(bucket)
        split = train if row["split"] == "train" else validation
        split[bucket].append((row["native_us"], row["native_us"] - row["rs_us"]))
    if not runtime_key:
        raise ValueError("No paired measurements")

    buckets = {}
    for bucket, pairs in train.items():
        held_out = validation.get(bucket, [])
        if bucket in unsafe or len(pairs) < _MIN_TRAIN or len(held_out) < _MIN_VALIDATION:
            continue
        estimate = _estimate(pairs, held_out)
        buckets[bucket] = {**asdict(estimate), "validation_samples": len(held_out), "p90_guard_passed": True}
    table = {"version": _VERSION, "runtime_key": runtime_key, "pcp_layout": pcp_layout, "buckets": buckets}
    report = {
        "covered_buckets": len(buckets),
        "excluded_buckets": len(train.keys() | validation.keys()) - len(buckets),
        "validation_pairs": sum(map(len, validation.values())),
        "validation_replay": {f"{p}%": _replay(validation, buckets, p) for p in (0, 1, 3)},
    }
    return table, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Paired training and validation measurements in JSON Lines format")
    parser.add_argument("output", type=Path, help="New JSON profile path")
    args = parser.parse_args()
    try:
        with args.pairs.open(encoding="utf-8") as source:
            profile, summary = calibrate(source)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(profile, output, sort_keys=True, indent=2)
            output.write("\n")
        print(json.dumps(summary, sort_keys=True, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
