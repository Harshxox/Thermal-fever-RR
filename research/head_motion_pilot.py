"""Screen thermal head motion on the same eight clips as the forehead pilot.

Tracks subpixel vertical displacement on each side of the upper face, estimates
camera motion from the surrounding scene, and compares candidate frequencies.
All reported frequencies describe image motion; the clips have no identified
heartbeat reference. Run this script with the project Python from any directory.
"""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

from estimate_video_rates import HERE, ROOT, WIDTH, HEIGHT, track
from pulse_feasibility import peak


def native_clip(path):
    pts = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)], text=True)
    times = np.sort([float(t) for t in pts.splitlines() if t.strip()])
    times -= times[0]
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-i", str(path),
        "-an", "-filter_threads", "1", "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area",
        "-enc_time_base", "demux", "-fps_mode", "passthrough", "-pix_fmt", "gray",
        "-f", "rawvideo", "-"])
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, HEIGHT, WIDTH)
    if len(frames) != len(times) or not np.all(np.diff(times) > 0):
        raise ValueError(f"Cannot match native timestamps to frames in {path.name}")
    return frames, times


def displacement(previous, current, x, y, r):
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    upper = (yy > y-3.8*r) & (yy < y-0.7*r)
    left = upper & (xx > x-2.4*r) & (xx < x-0.15*r)
    right = upper & (xx < x+2.4*r) & (xx > x+0.15*r)
    # Keep the background above shoulder height and outside the face and watermark.
    background = (yy > HEIGHT*.12) & (yy < y-r) & (np.abs(xx-x) > 4*r)
    groups, sizes = [], []
    for mask in (left, right, background):
        corners = cv2.goodFeaturesToTrack(previous, 24, .015, 3, mask=mask.astype(np.uint8))
        points = corners if corners is not None else np.empty((0, 1, 2), dtype=np.float32)
        groups.append(points)
        sizes.append(len(points))
    if sum(sizes) == 0:
        return [np.nan] * 3
    points = np.concatenate(groups)
    params = dict(winSize=(11, 11), maxLevel=2)
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **params)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **params)
    good = (ok[:, 0] > 0) & (ok_back[:, 0] > 0) & (np.linalg.norm((back-points)[:, 0], axis=1) < .6)
    shift = (forward-points)[:, 0, 1]
    shift[~good] = np.nan
    blocks = np.split(shift, np.cumsum(sizes)[:2])
    return [np.nanmedian(block) if np.isfinite(block).sum() >= 4 else np.nan for block in blocks]


def examine(inputs):
    seed, rr, forehead = inputs
    frames, times = native_clip(ROOT / seed["video"])
    x, y, r = [round(float(seed[k])*WIDTH/120) for k in ("x_in_120", "y_in_160", "half_width_in_120")]
    centers, tracking = track([cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames],
                              x, y, r, np.argmin(abs(times-1.9)))
    # Select by timestamp continuity only, before looking at any candidate rate.
    runs = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > .45)+1)
    run = max(runs, key=lambda ix: times[ix[-1]]-times[ix[0]])
    duration = times[run[-1]]-times[run[0]]
    output = {"video": seed["video"], "continuous_window_s": round(duration, 2),
              "motion_cycles_min": "", "left_cycles_min": "", "right_cycles_min": "",
              "first_half_cycles_min": "", "second_half_cycles_min": "",
              "background_flow_coverage": "", "relation_to_respiration": "",
              "technical_status": "review", "reason": "", "heart_rate_beats_min": ""}
    if duration < 20:
        output["reason"] = "short continuous window"
        return output
    samples = np.asarray([displacement(frames[i-1], frames[i], *centers[i-1], r) for i in run[1:]])
    dt = np.diff(times[run])
    velocity = samples / dt[:, None]
    mid = (times[run[1:]] + times[run[:-1]])/2
    coverage = np.mean(np.isfinite(velocity), axis=0)
    output["background_flow_coverage"] = round(coverage[2], 3)
    if min(coverage) < .8:
        output["reason"] = "sparse face or background tracking"
        return output
    fs = 1/np.median(dt)
    grid = np.arange(mid[0], mid[-1], 1/fs)
    traces = []
    reasons = []
    for column in velocity.T:
        valid = np.isfinite(column)
        if np.max(np.diff(mid[valid])) > .6:
            reasons.append("feature tracking gap")
        traces.append(np.interp(grid, mid[valid], column[valid]))
    left, right, bg = traces
    signals = np.column_stack([left-bg, right-bg, bg])
    trim = round(2*fs)
    filt = sosfiltfilt(butter(3, [.8, 2], btype="bandpass", fs=fs, output="sos"), signals, axis=0)[trim:-trim]
    a, b, control = filt.T
    shared = (a+b)/2
    rate, concentration = peak(shared, fs)
    lr, lp = peak(a, fs)
    rr_side, rp = peak(b, fs)
    halves = [peak(half, fs)[0] for half in np.array_split(shared, 2)]
    bg_rate, bg_power = peak(control, fs)
    output.update(motion_cycles_min=round(rate, 1), left_cycles_min=round(lr, 1),
                  right_cycles_min=round(rr_side, 1), first_half_cycles_min=round(halves[0], 1),
                  second_half_cycles_min=round(halves[1], 1))
    if np.mean(tracking[run] >= .55) < .85:
        reasons.append("weak face tracking")
    if min(lp, rp, concentration) < .30 or max(abs(rate-k) for k in (lr, rr_side)) > 5:
        reasons.append("weak or inconsistent regional peak")
    if max(abs(rate-k) for k in halves) > 6:
        reasons.append("inconsistent halves")
    if bg_power >= .30 and abs(bg_rate-rate) < 4:
        reasons.append("background peak overlaps")
    breath = rr["rr_estimate_br_min"]
    if breath:
        near = any(abs(rate - n*float(breath)) <= 3 for n in range(2, 7))
        output["relation_to_respiration"] = "possible breathing harmonic" if near else "outside checked harmonics"
        if near:
            reasons.append("ambiguous breathing harmonic")
    else:
        output["relation_to_respiration"] = "breathing reference uncertain"
    if forehead["technical_screen"] != "repeatable image oscillation":
        agreement = "unconfirmed by forehead intensity"
    else:
        agreement = "forehead intensity available"
    output["technical_status"] = "review" if reasons else "repeatable motion; cardiac origin unknown"
    output["reason"] = " | ".join(dict.fromkeys(reasons + [agreement]))
    return output


def load_csv(name):
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        return {r["video"]:r for r in csv.DictReader(f)}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    regions = load_csv("nasal_regions.csv")
    breathing = load_csv("video_estimates.csv")
    pilot = load_csv("pulse_feasibility.csv")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(examine, [(regions[v], breathing[v], pilot[v]) for v in pilot]))
    with (HERE / "head_motion_pilot.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
