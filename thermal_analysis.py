"""Measure the central forehead in thermal images and recorded video."""

import base64
import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
ANCHOR_MS = 1900
DISPLAY_NOTE = "The display scale runs from 0 to 255. This export has no verified Celsius scale."
SIMULATION_NOTE = "Simulated from display brightness on an assumed 31–38 °C scale. Actual forehead and oral temperatures are unknown."
ENCODINGS = {"display", "celsius", "centikelvin"}


def requested_forehead(values):
    if "forehead_x" not in values and "forehead_y" not in values:
        return None
    try:
        point = tuple(float(values[key]) for key in ("forehead_x", "forehead_y"))
    except (KeyError, ValueError, TypeError):
        raise ValueError("Supply both forehead coordinates as fractions between 0 and 1.") from None
    if not all(0 < coordinate < 1 for coordinate in point):
        raise ValueError("Forehead coordinates must lie inside the reference frame.")
    return point


@lru_cache(maxsize=1)
def saved_foreheads():
    with (ROOT / "research" / "forehead_regions.csv").open(encoding="utf-8") as stream:
        return {r["video"]: (int(r["x_in_120"])/120, int(r["y_in_160"])/160)
                if r["x_in_120"] else None for r in csv.DictReader(stream)}


def encode_image(image):
    return base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")


def preview(image):
    h, w = image.shape[:2]
    scale = min(1, 576/max(w, h))
    return cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_AREA)


def detect_forehead(frame):
    # Require agreement on two renderings. A single landmark fit can latch onto
    # the mouth or chin in a low-angle thermal image.
    import mediapipe as mp
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    views = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
             cv2.cvtColor(255-gray, cv2.COLOR_GRAY2RGB),
             cv2.cvtColor(255-cv2.createCLAHE(2, (8, 8)).apply(frame[:, :, 0]), cv2.COLOR_GRAY2RGB)]
    positions = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         min_detection_confidence=.45) as mesh:
        for view in views:
            faces = mesh.process(view).multi_face_landmarks
            if not faces:
                continue
            pts = faces[0].landmark
            left, right, top, nose = [np.array([pts[i].x, pts[i].y]) for i in (105, 334, 10, 4)]
            brow = (left+right)/2
            center = brow + .55*(top-brow)
            if not (top[1] < center[1] < brow[1] < nose[1] and np.all((center > 0) & (center < 1))):
                continue
            for previous in positions:
                if np.linalg.norm(center-previous) < .018:
                    return tuple((center+previous)/2)
            positions.append(center)
    return None


def patch_bounds(shape, point, context=False):
    h, w = shape[:2]
    x, y = round(point[0]*(w-1)), round(point[1]*(h-1))
    size = min(h, w)
    rx = max(2, round(size*(.14 if context else .030)))
    ry = max(1, round(size*(.12 if context else .011)))
    if x-rx < 0 or x+rx >= w or y-ry < 0 or y+ry >= h:
        return None
    return x-rx, y-ry, x+rx+1, y+ry+1


def tracked_point(reference, frame, point):
    bounds = patch_bounds(reference.shape, point, context=True)
    if bounds is None or reference.shape != frame.shape:
        return None
    x, y, right, bottom = bounds
    reference = cv2.GaussianBlur(reference, (7, 7), 1.8)
    frame = cv2.GaussianBlur(frame, (7, 7), 1.8)
    template = reference[y:bottom, x:right]
    # Require spatial texture, independent of the palette's color offset.
    if np.max(template.std(axis=(0, 1))) < 5:
        return None
    h, w = frame.shape[:2]
    margin = round(.18*min(w, h))
    sx, sy = max(0, x-margin), max(0, y-margin)
    area = frame[sy:min(h, bottom+margin), sx:min(w, right+margin)]
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (mx, my) = cv2.minMaxLoc(scores)
    # Reject a competing match away from the local peak.
    gap = max(3, round(.035*min(w, h)))
    scores[max(0, my-gap):my+gap+1, max(0, mx-gap):mx+gap+1] = -1
    if best < .50 or best-float(scores.max()) < .055:
        return None
    shift = np.float32([sx+mx-x, sy+my-y])
    initial = np.float32([point[0]*(w-1), point[1]*(h-1)])
    if best >= .83 and best-float(scores.max()) >= .09:
        return tuple((initial+shift)/[w-1, h-1])
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    other = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray[y:bottom, x:right], 60, .015, 4)
    if corners is None or len(corners) < 6:
        return None
    corners += np.float32([x, y])
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, corners, corners+shift,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(other, gray, forward, corners.copy(),
                                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    keep = (ok.ravel() != 0) & (back_ok.ravel() != 0) & (np.linalg.norm((back-corners)[:, 0], axis=1) < 1.5)
    if keep.sum() < 6:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(corners[keep], forward[keep], ransacReprojThreshold=2)
    if transform is None or inliers.sum() < max(6, .45*keep.sum()):
        return None
    center = transform[:, :2] @ initial + transform[:, 2]
    scale = np.linalg.norm(transform[:, 0])
    if not .8 <= scale <= 1.25 or np.linalg.norm(center-initial-shift) > .03*min(w, h):
        return None
    return tuple(center / [w-1, h-1])


def result_base():
    return {"temperature_region": "forehead", "forehead_skin_temp_c": None,
            "temperature_simulation": None,
            "forehead_temp_c": None, "forehead_temp_f": None, "fever_detected": None,
            "forehead_brightness": None, "forehead_mask_pixels": 0, "temperature_status": "unavailable",
            "forehead_reference_brightness": None, "forehead_brightness_range": None, "forehead_signal_scope": None,
            "calibration_note": DISPLAY_NOTE}


def median_temperature(samples):
    valid = samples[np.isfinite(samples)]
    if valid.size >= max(3, .8*samples.size):
        return round(float(np.median(valid)), 2)
    return None


def display_map(values):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(finite, [1, 99])
    normalized = (np.nan_to_num(values, nan=low)-low)*255/max(high-low, 1e-6)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def native_degrees(raw, encoding):
    if raw.ndim != 2:
        raise ValueError("The selected units require a single-channel camera temperature map.")
    if encoding == "centikelvin" and raw.dtype == np.uint16:
        values = raw.astype(np.float64)*.01 - 273.15
        values[raw == 0] = np.nan
        return values
    if encoding == "celsius" and raw.dtype in (np.float32, np.float64):
        return raw
    raise ValueError("The decoded pixel type does not match the selected camera temperature units.")


@lru_cache(maxsize=1)
def oral_regression():
    with (ROOT / "calibration_params.json").open(encoding="utf-8") as stream:
        fit = json.load(stream)
    return fit["slope"], fit["intercept"]


def simulate_display_temperature(gray_patch):
    skin = 31.0 + 7.0 * float(gray_patch.mean()) / 255.0
    slope, intercept = oral_regression()
    return {"forehead_c": round(skin, 2), "oral_c": round(slope * skin + intercept, 2)}


def frame_measurement(frame, point, debug=False, degrees=None, *, simulate=False):
    result = result_base()
    result["forehead_point"] = [round(float(v), 5) for v in point] if point is not None else None
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    bounds = patch_bounds(frame.shape, point) if point is not None else None
    annotated = frame.copy()
    if bounds:
        x, y, right, bottom = bounds
        mask[y:bottom, x:right] = 255
        patch = frame[y:bottom, x:right]
        gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if simulate:
            result["temperature_simulation"] = simulate_display_temperature(gray_patch)
            result["calibration_note"] = SIMULATION_NOTE
        result.update(forehead_mask_pixels=int(patch.shape[0]*patch.shape[1]),
                      forehead_brightness=float(np.median(gray_patch)),
                      forehead_signal_scope="image", temperature_status="display_only")
        cv2.rectangle(annotated, (x, y), (right-1, bottom-1), (0, 255, 255), 1)
        if degrees is not None:
            temperature = median_temperature(degrees[y:bottom, x:right])
            if temperature is not None:
                result.update(forehead_skin_temp_c=temperature,
                              temperature_status="measured", calibration_note="Median forehead surface temperature in the declared camera units.")
            else:
                result.update(temperature_status="unavailable", calibration_note="Too few valid temperature pixels in the forehead patch.")
    else:
        result["calibration_note"] = "Forehead could not be localized. Select its center on the reference image."
    small = preview(annotated)
    result["annotated_image"] = encode_image(small)
    if debug:
        result["images"] = {"original_thermal": encode_image(preview(frame)),
                            "forehead_mask": encode_image(mask), "annotated_result": result["annotated_image"]}
    return result


def analyze_thermal_frame(thermal_image, debug=False, source_name="frame", *, point=None, encoding="display"):
    if thermal_image is None or thermal_image.size == 0:
        return {"error": "Empty or unreadable thermal frame."}
    raw = thermal_image
    degrees = None
    if encoding not in ENCODINGS:
        raise ValueError("Unknown camera temperature encoding.")
    if encoding != "display":
        degrees = native_degrees(raw, encoding)
    if raw.dtype != np.uint8:
        raw = display_map(degrees if degrees is not None else raw.astype(np.float64))
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    source = "Manual selection" if point is not None else "Facial landmarks"
    if point is None:
        point = detect_forehead(preview(raw))
    result = frame_measurement(raw, point, debug, degrees,
                               simulate=encoding == "display" and thermal_image.dtype == np.uint8)
    result["forehead_location_method"] = source
    return result


def analyze_single_image(image_path, debug=False, *, point=None, encoding="display"):
    return analyze_thermal_frame(cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED), debug,
                                 point=point, encoding=encoding)


def analyze_video_temperature(video_path, num_samples=5, debug=False, *, recording=None, point=None, encoding="display"):
    if encoding not in ("display", "centikelvin"):
        raise ValueError("Videos support display colors or native 16-bit centikelvin camera pixels.")
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1:
            return {**result_base(), "error": "The video has no readable frames."}
        if encoding == "centikelvin":
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        cap.set(cv2.CAP_PROP_POS_MSEC, ANCHOR_MS)
        ok, anchor = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, anchor = cap.read()
        if not ok:
            return {**result_base(), "error": "The video reference frame could not be read."}
        if encoding == "centikelvin":
            anchor = cv2.cvtColor(display_map(native_degrees(anchor, encoding)), cv2.COLOR_GRAY2BGR)
        anchor = preview(anchor)
        source = "Manual selection"
        if point is None:
            if recording in saved_foreheads():
                point = saved_foreheads()[recording]
                source = "Reviewed reference frame"
            else:
                point = detect_forehead(anchor)
                source = "Facial landmarks"
        result = frame_measurement(anchor, point, debug)
        indices = np.linspace(0, count-1, min(num_samples, count), dtype=int)
        readings = []
        simulations = []
        temperatures = []
        diagnostics = []
        if result["forehead_mask_pixels"]:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                found = None
                degrees = None
                if ok:
                    if encoding == "centikelvin":
                        degrees = native_degrees(frame, encoding)
                        frame = cv2.cvtColor(display_map(degrees), cv2.COLOR_GRAY2BGR)
                    frame = preview(frame)
                    found = tracked_point(anchor, frame, point)
                bounds = patch_bounds(frame.shape, found) if found is not None else None
                if bounds:
                    x, y, right, bottom = bounds
                    signal = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
                    readings.append(float(np.median(signal)))
                    if encoding == "display":
                        simulations.append(simulate_display_temperature(signal))
                temperature = None
                if bounds and degrees is not None:
                    native_bounds = patch_bounds(degrees.shape, found)
                    if native_bounds:
                        nx, ny, nr, nb = native_bounds
                        temperature = median_temperature(degrees[ny:nb, nx:nr])
                        if temperature is not None:
                            temperatures.append(temperature)
                diagnostics.append({"frame": int(index), "tracked": bool(bounds),
                                    "forehead_skin_temp_c": temperature,
                                    "forehead_brightness": readings[-1] if bounds else None})
    finally:
        cap.release()
    # Keep the independently marked reference separate from the video median.
    # A failed automatic landmark fit has no independently checked location.
    reference_brightness = (result["forehead_brightness"] if encoding == "display"
                            and source in ("Manual selection", "Reviewed reference frame") else None)
    result.update(forehead_location_method=source, sampled_frames_count=len(indices),
                  usable_frames_count=len(readings), skipped_frames_count=len(indices)-len(readings),
                  per_frame_diagnostics=diagnostics, forehead_brightness=None,
                  forehead_signal_scope=None, forehead_reference_brightness=reference_brightness)
    minimum = len(indices)//2 + 1
    if len(readings) >= minimum:
        if simulations:
            result["calibration_note"] = SIMULATION_NOTE
            result["temperature_simulation"] = {
                key: round(float(np.mean([sample[key] for sample in simulations])), 2)
                for key in ("forehead_c", "oral_c")
            }
        result.update(forehead_brightness=float(np.median(readings)), forehead_signal_scope="tracked_frames",
                      forehead_brightness_range=[min(readings), max(readings)] if len(readings) >= 2 else None)
    elif result["forehead_mask_pixels"]:
        result.update(temperature_status="unavailable",
                      calibration_note="Forehead tracking was inconsistent across the sampled frames.")
        if reference_brightness is not None:
            result.update(forehead_signal_scope="reference_frame",
                          calibration_note="The reviewed forehead patch supplies one reference-frame reading. This export has no verified Celsius scale.")
    if encoding == "centikelvin" and result["forehead_brightness"] is not None:
        if len(temperatures) >= minimum:
            result.update(forehead_skin_temp_c=round(float(np.median(temperatures)), 2),
                          temperature_status="measured", calibration_note="Median forehead surface temperature from native camera pixels.")
        else:
            result.update(temperature_status="unavailable", calibration_note="Too few frames contained valid forehead temperatures.")
    result["note"] = f"Forehead tracked in {len(readings)} of {len(indices)} sampled frames."
    return result
