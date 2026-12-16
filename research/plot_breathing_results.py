"""Plot the training comparisons and the first timestamped test clip passing the checks."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from estimate_video_rates import FS, HERE, ROOT, WIDTH, read_clip, track, extract_signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    table = pd.read_csv(HERE / "video_estimates.csv")
    train = table.dropna(subset=["filename_reference"])
    test = table[table.video.str.contains("/test/")].sort_values("video")
    passing = test[test.rr_estimate_br_min.notna()]
    example = (passing if len(passing) else test).iloc[0]
    with (HERE / "nasal_regions.csv").open(newline="") as f:
        seed = next(r for r in csv.DictReader(f) if r["video"] == example.video)
    frames = read_clip(ROOT / example.video, args.cache_dir)
    x, y, radius = [round(float(seed[key]) * WIDTH / 120)
                    for key in ("x_in_120", "y_in_160", "half_width_in_120")]
    centers, _ = track(frames, x, y, radius)
    _, trace, _ = extract_signals(frames, centers, radius)
    trace = trace[6:-6]
    peaks, _ = find_peaks(trace, distance=6, prominence=max(0.4*np.std(trace), 1e-7))
    normal = trace / max(np.std(trace), 1e-7)
    times = (np.arange(len(normal)) + 6) / FS
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios":[1, 1.5]})
    for label, group in train.groupby("rr_status"):
        color = "#007d79" if label.startswith("passed") else "#adb7bf"
        left.scatter(group.filename_reference, group.contrast_spectral_candidate_br_min,
                     color=color, alpha=.75, s=26, label=f"{label} (n={len(group)})")
    left.plot([5,31], [5,31], "--", color="#555", linewidth=1)
    left.set(xlim=(5,31), ylim=(5,31), xlabel="Filename count or pacing target (breaths/min)",
             ylabel="Nasal spectrum candidate (breaths/min)", title="Training recordings")
    left.legend(frameon=False, fontsize=8)
    right.plot(times, normal, lw=1.5, color="#236493")
    right.scatter(times[peaks], normal[peaks], s=23, color="#d65b2b", label="Detected peaks", zorder=3)
    right.set(title=f"{Path(example.video).stem}  |  {example.contrast_spectral_candidate_br_min:.1f} breaths/min",
              xlabel="Time in clip (s)", ylabel="Nasal contrast (standard deviations)")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.tight_layout(pad=1.5)
    fig.savefig(HERE / "breathing_results.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
