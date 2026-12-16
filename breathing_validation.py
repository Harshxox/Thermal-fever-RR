"""Compare accepted estimates with independent counts over the same video interval."""

import csv
from math import isfinite

from breathing_signal import TRIM_SECONDS


def timed_counts(path):
    counts = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if not row["breath_count"].strip():
                    continue
                key = row["recording"]
                try:
                    count = int(row["breath_count"])
                    start, end = float(row["start_s"]), float(row["end_s"])
                    if count < 0 or not (isfinite(start) and isfinite(end) and 0 <= start < end):
                        raise ValueError
                    value = (start, end, count)
                except (TypeError, ValueError):
                    value = None
                # Multiple counts require reconciliation before use.
                counts[key] = None if key in counts else value
    return counts


def matched_rate(counts, recording, analyzed_seconds):
    entry = counts.get(recording)
    if not entry or not analyzed_seconds:
        return None
    start, end, count = entry
    if start != TRIM_SECONDS or end - start != float(analyzed_seconds):
        return None
    return 60 * count / (end - start)


def validation_summary(results_path, counts):
    summary = {}
    if not results_path.is_file():
        return summary
    with results_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = summary.setdefault(row["split"], {
                "clips": 0, "accepted": 0, "matched": 0, "paired": 0, "absolute_error_sum": 0.0})
            group["clips"] += 1
            ref = matched_rate(counts, row["recording"], row["analyzed_seconds"])
            group["matched"] += int(ref is not None)
            if row["quality"] == "usable" and row["usable_rr_br_min"]:
                group["accepted"] += 1
                if ref is not None:
                    group["absolute_error_sum"] += abs(float(row["usable_rr_br_min"]) - ref)
                    group["paired"] += 1
    for group in summary.values():
        error = group.pop("absolute_error_sum")
        group["mae_br_min"] = error / group["paired"] if group["paired"] else None
    return summary
