"""Run the breathing-rate experiment on the two local FLIR folders.

Run from the project root with the project's Python and ffmpeg/ffprobe on PATH.
The CSV of nasal regions contains one approximate manual location at 1.9 s per
clip. All estimator inputs are image pixels, positions, and elapsed time.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

# Shared symbols are also used by the other offline experiments.
from breathing_signal import (
    FS, HEIGHT, WIDTH, decoded_clip, extract_signals, measure_regions, read_clip, track,
)


def estimate(row, cache):
    path = ROOT / row["video"]
    scale = WIDTH / 120
    x, y, radius = [round(float(row[k]) * scale) for k in ("x_in_120", "y_in_160", "half_width_in_120")]
    with decoded_clip(path, cache) as frames:
        features, _, _, _ = measure_regions(frames, x, y, radius)
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=avg_frame_rate", "-of", "json", str(path)]))
    numerator, denominator = map(int, metadata["streams"][0]["avg_frame_rate"].split("/"))
    return {"video": row["video"], "source_fps": round(numerator / denominator, 2), **features,
            "hr_estimate_beats_min": "", "hr_status": "independent pulse not established"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, help="Optional folder of 216x288, 4 fps FFV1 copies")
    parser.add_argument("--output", type=Path, default=HERE / "video_estimates.csv")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with (HERE / "nasal_regions.csv").open(encoding="utf-8", newline="") as f:
        regions = list(csv.DictReader(f))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda row: estimate(row, args.cache_dir), regions))
    # Join filename annotations only after estimation.
    for r in results:
        rel = Path(r["video"])
        nums = re.findall(r"\d+", rel.stem)
        training = rel.parent.name == "traning"
        r["filename_reference"] = int(nums[-1]) if training and nums else ""
        r["reference_type"] = (
            "pacer target" if "pacer" in rel.stem.lower() else "normal breathing filename"
        ) if training else "timestamped test clip"
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda item: item["video"].lower()))


if __name__ == "__main__":
    main()
