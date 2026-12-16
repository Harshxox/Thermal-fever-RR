"""Test for a repeatable forehead oscillation at native frame timing in eight FLIR clips.

Frequencies in the output are image oscillations. Identifying a cardiac origin
requires synchronized pulse or ECG reference data.
"""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, periodogram, sosfiltfilt

from estimate_video_rates import HERE, ROOT, WIDTH, HEIGHT, track


def peak(trace, fs):
    f, p = periodogram(trace, fs=fs, window="hann", nfft=max(2048, len(trace)))
    band = (f >= 0.8) & (f <= 2.0)
    f, p = f[band], p[band]
    hz = f[np.argmax(p)]
    fraction = sum(p[np.abs(f-hz) <= 0.08]) / max(sum(p), 1e-12)
    return hz * 60, fraction


def probe(row):
    path = ROOT / row["video"]
    packets = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)], text=True)
    time = np.sort([float(t.strip()) for t in packets.splitlines() if t.strip()])
    time -= time[0]
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-i", str(path), "-an",
        "-filter_threads", "1", "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area",
        "-enc_time_base", "demux", "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if len(frames) != len(time) or not np.all(np.diff(time) > 0):
        raise ValueError(f"Frame timestamp mismatch in {path.name}")
    fs = (len(time)-1) / time[-1]
    x, y, r = [round(float(row[k]) * WIDTH / 120)
               for k in ("x_in_120", "y_in_160", "half_width_in_120")]
    centers, tracking = track(frames, x, y, r, np.argmin(abs(time-1.9)))
    signals = []
    for frame, (cx, cy) in zip(frames, centers):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        def forehead(dx):
            px = int(np.clip(cx + dx * r, r, WIDTH-r))
            py = int(np.clip(cy - 3.1 * r, r, HEIGHT-r))
            h = max(2, r//2)
            return gray[py-h:py+h, px-h:px+h].mean()
        signals.append([forehead(-1), forehead(1), gray[6:16, WIDTH-20:WIDTH-6].mean(), cx, cy])
    grid = np.arange(0, time[-1], 1/fs)
    signals = np.column_stack([np.interp(grid, time, col) for col in np.asarray(signals).T])
    filt = butter(3, [0.8, 2.0], btype="bandpass", fs=fs, output="sos")
    trim = round(2*fs)
    traces = sosfiltfilt(filt, signals, axis=0)[trim:-trim]
    left, right, bg, dx, dy = traces.T
    left_rate, lp = peak(left, fs)
    right_rate, rp = peak(right, fs)
    shared = (left+right)/2
    rate, _ = peak(shared, fs)
    halves = [peak(h, fs)[0] for h in np.array_split(shared, 2)]
    controls = [peak(c, fs) for c in (bg, dx, dy) if np.std(c) > 1e-6]
    failures = []
    if np.mean(tracking >= .55) < .85:
        failures.append("weak tracking")
    if min(lp, rp) < .30 or max(abs(rate-h) for h in (left_rate, right_rate)) > 5:
        failures.append("forehead regions disagree or have weak peaks")
    if max(abs(rate-h) for h in halves) > 6:
        failures.append("unstable across halves")
    if any(abs(rate-cr) < 4 and power > .30 for cr, power in controls):
        failures.append("background or motion peak overlaps")
    return {"video": row["video"], "native_avg_fps": round(fs, 2),
            "max_frame_gap_s": round(float(np.max(np.diff(time))), 3),
            "left_forehead_cycles_min": round(left_rate, 1), "right_forehead_cycles_min": round(right_rate, 1),
            "first_half_cycles_min": round(halves[0], 1), "second_half_cycles_min": round(halves[1], 1),
            "technical_screen": "review" if failures else "repeatable image oscillation",
            "reason": " | ".join(failures), "heart_rate_beats_min": ""}


def main():
    cv2.setNumThreads(1)
    with (HERE / "nasal_regions.csv").open(newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if "/test/" in r["video"]), key=lambda r:r["video"])
    dates = sorted({Path(r["video"]).stem.split("_")[1] for r in rows})
    pilot = []
    for date in dates:
        group = [r for r in rows if date in Path(r["video"]).stem]
        pilot.extend(group[i] for i in np.linspace(0, len(group)-1, 4).astype(int))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(probe, pilot))
    with (HERE / "pulse_feasibility.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
