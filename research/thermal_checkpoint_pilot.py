"""Domain-transfer pilot for AMPNet's frozen, thermal-only T3EDSAN-CS weights.

Pass a checkout of Ogoskino/AMPNet-rPPG at revision
365f28505d09a8219857ad9dcc29149cbf8f04c4. This pilot uses the released
weights on CPU and only the user's recorded videos as experimental input.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

from head_motion_pilot import HERE, ROOT, WIDTH, HEIGHT, load_csv, native_clip, track
from pulse_feasibility import peak


MODEL_FPS = 28   # Time-preserving interpolation to the release's example clock.
WINDOW = 128
STRIDE = 64


def source_crops(row):
    frames, times = native_clip(ROOT / row["video"])
    x, y, r = [round(float(row[k])*WIDTH/120) for k in ("x_in_120", "y_in_160", "half_width_in_120")]
    centers, scores = track([cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames],
                            x, y, r, np.argmin(abs(times-1.9)))
    runs = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > .45)+1)
    run = max(runs, key=lambda ix: times[ix[-1]]-times[ix[0]])
    midpoint = (times[run[0]]+times[run[-1]])/2
    run = run[np.abs(times[run]-midpoint) <= 16]  # Up to 32 contiguous seconds.
    if times[run[-1]] - times[run[0]] < 20:
        raise ValueError(f"Short block in pilot clip {row['video']}")
    side = int(round(6.5*r))
    face, background = [], []
    bg_x = int(WIDTH*.87) if np.median(centers[run, 0]) < WIDTH/2 else int(WIDTH*.13)
    for i in run:
        cx, cy = centers[i]
        left = int(np.clip(cx-side//2, 0, WIDTH-side))
        top = int(np.clip(cy-side*.58, 0, HEIGHT-side))
        face.append(cv2.resize(frames[i, top:top+side, left:left+side], (64, 64), interpolation=cv2.INTER_AREA))
        patch = frames[i, int(.13*HEIGHT):int(.13*HEIGHT)+18, bg_x-9:bg_x+9]
        background.append(cv2.resize(patch, (64, 64)))
    return times[run]-times[run[0]], face, background, np.mean(scores[run] >= .55)


def interpolate(times, crops, grid):
    images = np.asarray(crops, dtype=np.float32)
    following = np.clip(np.searchsorted(times, grid), 1, len(times)-1)
    prev = following-1
    alpha = ((grid-times[prev])/(times[following]-times[prev]))[:, None, None].astype(np.float32)
    result = images[prev] + alpha*(images[following]-images[prev])
    return result/max(1, float(result.max()))


def waveform(model, images, torch):
    # Blend overlapping predictions so segment boundaries do not become step changes.
    starts = list(range(0, len(images)-WINDOW+1, STRIDE))
    end = starts[-1]+WINDOW
    accum, weights = np.zeros(end), np.zeros(end)
    window_weights = np.hanning(WINDOW+2)[1:-1]
    with torch.inference_mode():
        for start in starts:
            sample = np.ascontiguousarray(images[start:start+WINDOW][None, None])
            pred = model(torch.from_numpy(sample)).numpy().reshape(WINDOW)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite waveform")
            accum[start:start+WINDOW] += (pred-pred.mean())*window_weights
            weights[start:start+WINDOW] += window_weights
    signal = accum/weights
    trim = WINDOW//2
    return sosfiltfilt(butter(3, [.8, 2], btype="bandpass", fs=MODEL_FPS, output="sos"), signal)[trim:-trim]


def run(row, model, torch):
    time, face, bg, tracking = source_crops(row)
    grid = np.arange(0, time[-1], 1/MODEL_FPS)
    face = interpolate(time, face, grid)
    bg = interpolate(time, bg, grid)
    frozen = np.broadcast_to(face[len(face)//2], face.shape)
    signal, background, static = [waveform(model, arr, torch) for arr in (face,bg,frozen)]
    rate, power = peak(signal, MODEL_FPS)
    halves = [peak(h, MODEL_FPS)[0] for h in np.array_split(signal, 2)]
    bg_rate, bg_power = peak(background, MODEL_FPS)
    static_rate, static_power = peak(static, MODEL_FPS)
    reasons = []
    if tracking < .85:
        reasons.append("weak face tracking")
    if power < .30 or max(abs(half-rate) for half in halves) > 6:
        reasons.append("weak or unstable face waveform")
    for label, control, cr, cp in (("background",background,bg_rate,bg_power),
                                   ("frozen face",static,static_rate,static_power)):
        if abs(cr-rate) < 4 and cp >= .30 and np.std(control) >= .25*np.std(signal):
            reasons.append(label+" peak overlaps")
    return {"video": row["video"], "native_window_s": round(time[-1], 2),
            "face_cycles_min": round(rate, 1), "half1_cycles_min": round(halves[0], 1),
            "half2_cycles_min": round(halves[1], 1), "face_peak_power_fraction": round(power, 3),
            "background_cycles_min": round(bg_rate,1), "frozen_face_cycles_min": round(static_rate,1),
            "background_to_face_rms": round(np.std(background)/max(np.std(signal), 1e-12), 3),
            "frozen_to_face_rms": round(np.std(static)/max(np.std(signal), 1e-12), 3),
            "waveform_status": "review" if reasons else "repeatable model output",
            "reason": " | ".join(reasons), "verified_heart_rate_beats_min": ""}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.model_repo.resolve()))
    import torch
    from src.inference import load_model
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = load_model("t3edsan-cs", device="cpu")
    seeds = load_csv("nasal_regions.csv")
    pilot = load_csv("pulse_feasibility.csv")
    results = []
    for video in pilot:
        results.append(run(seeds[video], model, torch))
        print(f"Evaluated {len(results)} of {len(pilot)} clips", flush=True)
    with (HERE / "thermal_checkpoint_pilot.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=results[0].keys())
        out.writeheader()
        out.writerows(results)
