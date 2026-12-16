"""Tracked-nose spectral breathing rate used by both dashboard video routes."""

import base64
import csv
import filecmp
import json
import re
import subprocess
import os
from tempfile import NamedTemporaryFile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import sosfiltfilt

from breathing_signal import (
    FILTER, FS, HEIGHT, WIDTH, TRIM_SECONDS, breath_peaks, correlation, decoded_clip, measure_regions, spectral_rate,
)

ROOT = Path(__file__).resolve().parent
METHOD = "tracked_nasal_spectrum"
SPLITS = {"training": "traning", "test": "test"}
RIDGE_PATH = ROOT / "models" / "breathing_ridge.json"


def recordings():
    """Only files present in an immediate dataset directory receive an ID."""
    items = {}
    for split, directory in SPLITS.items():
        for path in sorted((ROOT / "video" / directory).glob("*.mp4"), key=lambda p: p.name.casefold()):
            if not path.is_file():
                continue
            stem = path.stem.strip().lower()
            is_paced = "pacer" in stem
            pattern = r"(\d+)\s*\)?\s*(?:pacer)?$" if is_paced else r"_(\d{1,2})$"
            match = re.search(pattern, stem) if split == "training" else None
            label = int(match[1]) if match else None
            key = f"{split}/{path.name}"
            items[key] = {"id": key, "filename": path.name, "split": split, "label_bpm": label,
                          "reference_type": ("Pacer target" if is_paced else "Filename count") if label else None,
                          "path": path}
    return items


def match_upload(path, filename):
    for item in recordings().values():
        if item["filename"].casefold() == filename.casefold() and filecmp.cmp(path, item["path"], shallow=False):
            return item
    return None


@lru_cache(maxsize=1)
def saved_regions():
    source = ROOT / "research" / "nasal_regions.csv"
    if not source.is_file():
        return {}
    with source.open(newline="", encoding="utf-8") as f:
        return {r["video"]: (float(r["x_in_120"])/120, float(r["y_in_160"])/160,
                             float(r["half_width_in_120"])/120) for r in csv.DictReader(f)}


def requested_region(values):
    keys = ("nose_x", "nose_y", "nose_radius")
    if not any(k in values for k in keys):
        return None
    try:
        x, y, r = (float(values[k]) for k in keys)
    except (KeyError, ValueError, TypeError):
        raise ValueError("Supply numeric nose_x, nose_y and nose_radius together.") from None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0.015 <= r <= 0.15):
        raise ValueError("Nose coordinates must be in [0, 1] and the half-width in [0.015, 0.15].")
    return x, y, r


def detect_nose(frame):
    try:
        import mediapipe as mp
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                            min_detection_confidence=0.35) as mesh:
            faces = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks
            if not faces:
                inverted = 255 - cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = mesh.process(cv2.cvtColor(inverted, cv2.COLOR_GRAY2RGB)).multi_face_landmarks
    except (ImportError, AttributeError, RuntimeError):
        return None
    if not faces:
        return None
    pts = faces[0].landmark
    x, y = (pts[4].x + pts[13].x)/2, (pts[4].y + pts[13].y)/2
    if not (0 < x < 1 and 0 < y < 1):
        return None
    return x, y, float(np.clip(abs(pts[98].x - pts[327].x)*0.55, .018, .12))


@lru_cache(maxsize=1)
def _load_ridge(revision):
    with RIDGE_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def ridge_model():
    try:
        return _load_ridge(RIDGE_PATH.stat().st_mtime_ns)
    except FileNotFoundError:
        return None


def ridge_comparison(features, recording):
    model = ridge_model()
    if not model or not features:
        return None
    group = model["training_groups"].get(recording)
    fit = model["held_out"][group] if group else model["full"]
    values = [features[k] if features[k] != "" else fill for k, fill in zip(model["features"], fit["fill"])]
    rate = round(float(np.dot(values, fit["weights"]) + fit["intercept"]), 1)
    return {"bpm": rate, "evaluation": "participant held out" if group else "trained on all training clips"}


def analyze_frames(frames, region, region_source, debug=False):
    count = len(frames)
    anchor = min(round(1.9 * FS), count - 1)
    frame = frames[anchor]
    result = {"method": METHOD, "respiratory_rate_bpm": None, "candidate_bpm": None, "total_breaths": None,
              "duration_seconds": count/FS, "analyzed_seconds": 0, "fps": FS, "total_frames": count,
              "confidence": "unavailable", "quality_reasons": [], "roi_method": None, "rr_category": None,
              "roi_frame": base64.b64encode(cv2.imencode(".png", frame)[1]).decode("ascii"),
              "anchor_seconds": anchor/FS, "region": None, "signal": None}
    if count/FS < 8:
        result["error"] = "The clip is too short. At least 8 seconds are needed for filtering."
        return result
    if region is None:
        region = detect_nose(frame)
        region_source = "Face Mesh"
    if region is None:
        result["error"] = "The nose could not be located. Mark it on the reference frame and analyze again."
        return result
    x, y, radius = region
    radius = max(2, round(radius*WIDTH))
    # The tracker needs enough surrounding face texture for its template.
    hw, hh = int(2.4*radius), int(1.8*radius)
    x, y = round(x*WIDTH), round(y*HEIGHT)
    result.update(roi_method=region_source, region={"x": x/WIDTH, "y": y/HEIGHT, "radius": radius/WIDTH})
    if not (hw <= x < WIDTH-hw and hh <= y < HEIGHT-hh):
        result["error"] = "The tracking area crosses the frame edge. Choose a smaller area or move the marker."
        return result
    features, raw, centers, cheeks = measure_regions(frames, x, y, radius)
    peaks = breath_peaks(raw)
    times = np.arange(len(raw))/FS + TRIM_SECONDS
    result.update(total_breaths=len(peaks), analyzed_seconds=len(raw)/FS,
                  tracking_fraction=features["tracking_fraction"],
                  frames_with_roi=round(features["tracking_fraction"]*len(raw)))
    if debug:
        result["debug"] = {"filtered_signal": raw.tolist(), "peaks_indices": peaks.tolist(),
                           "time_s": times.tolist(), "analysis_fps": FS}
    result["signal"] = {"fps": FS, "time_s": times.tolist(), "filtered": raw.round(4).tolist(),
                        "peak_times_s": times[peaks].tolist(), "peak_values": raw[peaks].round(4).tolist()}
    if np.std(raw) < 0.03:
        result["error"] = "Nasal brightness has too little variation to estimate breathing."
        return result
    rate, power = spectral_rate(raw)
    result.update(candidate_bpm=round(rate, 1), peak_power_fraction=round(power, 3), features=features)
    reasons = result["quality_reasons"]
    if len(raw)/FS * rate/60 < 3:
        reasons.append("Window covers fewer than three cycles at this frequency.")
    if features["tracking_fraction"] < .8:
        reasons.append("Nose tracking was inconsistent.")
    if power < .45:
        reasons.append("The breathing-frequency peak is weak.")
    if len(raw)/FS * rate/60 >= 4:
        halves = [spectral_rate(part)[0] for part in np.array_split(raw, 2)]
        if max(abs(v-rate) for v in halves) > 3:
            reasons.append("The two halves have different dominant rates.")
    # Use both facial motion and adjacent skin to check for a common artifact.
    motion_corr = max(correlation(raw, sosfiltfilt(FILTER, axis)) for axis in centers.T) if len(raw) > 21 else 0
    # Small shared edge pixels can make the cheek trace perfectly correlated
    # while carrying only a few percent of the amplitude of the nasal trace.
    common_brightness = np.std(cheeks) >= .25*np.std(raw) and correlation(raw, cheeks) > .8
    if common_brightness or motion_corr > .8:
        reasons.append("The waveform closely follows cheek brightness or head motion.")
    result["confidence"] = "review" if reasons else "usable"
    if not reasons:
        from respiratory_rate import classify_rr
        result.update(respiratory_rate_bpm=round(rate, 1), rr_category=classify_rr(rate)[0])
    return result


def estimate_breathing(video_path, debug=False, region=None, recording=None, *, cache=None):
    source = "Manual selection" if region else "Saved nose annotation"
    if region is None and recording:
        region = saved_regions().get(recording)
    try:
        path = Path(video_path)
        capture = cv2.VideoCapture(str(path))
        try:
            source_fps = capture.get(cv2.CAP_PROP_FPS)
        finally:
            capture.release()
        if 0 < source_fps <= 1:
            raise ValueError("The source frame rate is too low for the 0.10 to 0.50 Hz breathing band.")
        with decoded_clip(path, cache) as frames:
            result = analyze_frames(frames, region, source, debug)
        result["source_fps"] = round(source_fps, 3) if np.isfinite(source_fps) and source_fps > 0 else None
        return result
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError) as exc:
        if isinstance(exc, FileNotFoundError) and exc.filename == "ffmpeg":
            message = "FFmpeg is required to decode thermal video. Install it and add it to PATH."
        elif isinstance(exc, ValueError):
            message = str(exc)
        else:
            message = "The video could not be decoded. Check the file and try again."
        return {"method": METHOD, "respiratory_rate_bpm": None, "candidate_bpm": None,
                "confidence": "unavailable", "quality_reasons": [], "error": message, "signal": None}


def batch_row(item, cache):
    path = item["path"]
    recording = path.relative_to(ROOT).as_posix()
    rr = estimate_breathing(path, recording=recording, cache=cache)
    ridge = ridge_comparison(rr.get("features"), recording)
    return {"recording": recording, "split": item["split"], "reference_type": item["reference_type"],
            "reference_br_min": item["label_bpm"], "nasal_spectrum_br_min": rr.get("candidate_bpm"),
            "usable_rr_br_min": rr.get("respiratory_rate_bpm"), "quality": rr["confidence"],
            "reason": rr.get("error") or " ".join(rr["quality_reasons"]),
            "ridge_br_min": ridge["bpm"] if ridge else None, "ridge_evaluation": ridge["evaluation"] if ridge else None,
            "analyzed_seconds": rr.get("analyzed_seconds"), "detected_peaks": rr.get("total_breaths"),
            "tracking_fraction": rr.get("tracking_fraction")}


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    parser = argparse.ArgumentParser(description="Export live breathing estimates for the local thermal recordings.")
    parser.add_argument("--output", type=Path, default=ROOT / "research" / "breathing_results.csv")
    parser.add_argument("--cache-dir", type=Path, help="Optional matching FFV1 clips from the research preprocessing")
    args = parser.parse_args()
    items = list(recordings().values())
    if not items:
        parser.exit(1, "No local recordings found.\n")
    cv2.setNumThreads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda item: batch_row(item, args.cache_dir), items))
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
        tmp = f.name
    os.replace(tmp, args.output)
    print(f"Exported {len(results)} recordings to {args.output}")
