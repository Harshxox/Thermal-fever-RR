"""Shared decoding, nasal tracking and breathing-signal features for live and offline analysis."""

import mmap
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.signal import butter, find_peaks, periodogram, sosfiltfilt


FS = 4
TRIM_SECONDS = 1.5
WIDTH, HEIGHT = 216, 288
BAND = (0.10, 0.50)
FILTER = butter(3, BAND, btype="bandpass", fs=FS, output="sos")


@contextmanager
def decoded_clip(path, cache=None):
    # ffmpeg's fps filter uses presentation timestamps, including on variable-rate video.
    # Use the same intermediate pixel format on cached and uncached runs.
    with TemporaryDirectory() as work:
        small = cache / (path.stem + ".mkv") if cache else None
        if small is None or not small.exists():
            small = Path(work) / "resampled.mkv"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-threads", "3", "-i", str(path),
                 "-an", "-filter_threads", "1", "-vf", f"fps={FS},scale={WIDTH}:{HEIGHT}:flags=area",
                 "-c:v", "ffv1", "-threads", "1", str(small)], check=True)
        raw = Path(work) / "frames.bgr"
        with raw.open("wb") as output:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-filter_threads", "1",
                 "-i", str(small), "-map", "0:v:0", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                stdout=output, check=True)
        frame_bytes = HEIGHT * WIDTH * 3
        count, remainder = divmod(raw.stat().st_size, frame_bytes)
        if not count or remainder:
            raise ValueError("The video has no complete readable frames.")
        with raw.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            yield np.ndarray((count, HEIGHT, WIDTH, 3), dtype=np.uint8, buffer=mapped)


def read_clip(path, cache):
    with decoded_clip(path, cache) as frames:
        return frames.copy()


def track(frames, x, y, radius, anchor_frame=None):
    anchor = min(round(1.9 * FS) if anchor_frame is None else anchor_frame, len(frames) - 1)
    hw, hh = int(2.4 * radius), int(1.8 * radius)
    x = int(np.clip(x, hw, WIDTH - hw - 1))
    y = int(np.clip(y, hh, HEIGHT - hh - 1))
    template = cv2.cvtColor(frames[anchor], cv2.COLOR_BGR2GRAY)[y-hh:y+hh+1, x-hw:x+hw+1]
    centers = np.zeros((len(frames), 2), dtype=int)
    scores = np.zeros(len(frames))
    centers[anchor], scores[anchor] = (x, y), 1
    for indices in (range(anchor+1, len(frames)), range(anchor-1, -1, -1)):
        cx, cy = x, y
        for i in indices:
            gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            for margin in (max(8, radius), 4 * radius):
                left, top = max(0, cx-hw-margin), max(0, cy-hh-margin)
                right, bottom = min(WIDTH, cx+hw+margin+1), min(HEIGHT, cy+hh+margin+1)
                search = gray[top:bottom, left:right]
                match = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, location = cv2.minMaxLoc(match)
                nx, ny = left+location[0]+hw, top+location[1]+hh
                if score >= 0.55:
                    break
            if score >= 0.40:
                cx, cy = nx, ny
            centers[i], scores[i] = (cx, cy), score
    return centers, scores


def extract_signals(frames, centers, radius):
    hh = max(3, round(radius * 0.55))
    nose, cheeks = [], []
    for frame, (x, y) in zip(frames, centers):
        def patch(cx):
            cx = int(np.clip(cx, 0, WIDTH-1))
            return frame[y-hh:y+hh+1, max(0, cx-radius):min(WIDTH, cx+radius+1)].mean(axis=(0, 1))
        nose.append(patch(x))
        cheeks.append((patch(x-2*radius) + patch(x+2*radius)) / 2)
    nose, cheeks = np.asarray(nose), np.asarray(cheeks)
    luminance = np.array([0.114, 0.587, 0.299])
    raw = sosfiltfilt(FILTER, nose @ luminance)
    # Subtract the surrounding face to attenuate camera-wide palette changes.
    # First component combines the correlated color changes of this particular export.
    contrast = sosfiltfilt(FILTER, nose-cheeks, axis=0)
    left_vectors, singular_values, _ = np.linalg.svd(contrast, full_matrices=False)
    return raw, left_vectors[:, 0] * singular_values[0], sosfiltfilt(FILTER, cheeks @ luminance)


def spectral_rate(trace):
    frequencies, power = periodogram(trace, fs=FS, window="hann", nfft=max(1024, len(trace)))
    mask = (frequencies >= BAND[0]) & (frequencies <= BAND[1])
    f, p = frequencies[mask], power[mask]
    best = f[np.argmax(p)]
    concentration = p[np.abs(f - best) <= 2/60].sum() / max(p.sum(), 1e-12)
    return float(best * 60), float(concentration)


def breath_peaks(trace):
    return find_peaks(trace, distance=int(FS * 1.5), prominence=max(0.4 * np.std(trace), 1e-7))[0]


def interval_rate(trace):
    peaks = breath_peaks(trace)
    if len(peaks) < 3:
        return np.nan, len(peaks)
    return 60 * FS * (len(peaks) - 1) / (peaks[-1] - peaks[0]), len(peaks)


def correlation(a, b):
    if min(np.std(a), np.std(b)) < 1e-7:
        return 0.0
    return abs(float(np.corrcoef(a, b)[0, 1]))


def measure_regions(frames, x, y, radius):
    centers, scores = track(frames, x, y, radius)
    raw, contrast, cheeks = extract_signals(frames, centers, radius)
    # Exclude filter transients from both ends; all peak counts refer to this window.
    trim = int(FS * TRIM_SECONDS)
    movement = [sosfiltfilt(FILTER, centers[:, axis])[trim:-trim] for axis in (0, 1)]
    raw, contrast, cheeks = [signal[trim:-trim] for signal in (raw, contrast, cheeks)]
    raw_peak, _ = interval_rate(raw)
    raw_spectral, _ = spectral_rate(raw)
    rate, concentration = spectral_rate(contrast)
    peak_rate, peak_count = interval_rate(contrast)
    halves = np.array_split(contrast, 2)
    half_rates = [spectral_rate(half)[0] for half in halves]
    coverage = np.mean(scores[trim:-trim] >= 0.55)
    control_corr = max(correlation(contrast, v) for v in [cheeks, *movement])
    reasons = []
    if len(contrast) / FS < 25:
        reasons.append("short window")
    if coverage < 0.85:
        reasons.append("weak tracking")
    if concentration < 0.45:
        reasons.append("diffuse spectrum")
    if not np.isfinite(peak_rate) or abs(peak_rate - rate) > 3:
        reasons.append("peak and spectrum disagree")
    if max(abs(h - rate) for h in half_rates) > 3:
        reasons.append("rate varies across halves")
    if control_corr > 0.8:
        reasons.append("matches motion or cheek signal")
    features = {
        "analyzed_seconds": len(contrast) / FS,
        "rr_estimate_br_min": round(rate, 1) if not reasons else "",
        "rr_status": "passed research checks" if not reasons else "review",
        "review_reason": " | ".join(reasons),
        "detected_peaks_in_window": peak_count,
        "nasal_mean_peak_interval_br_min": round(raw_peak, 1) if np.isfinite(raw_peak) else "",
        "nasal_mean_spectral_br_min": round(raw_spectral, 1),
        "contrast_spectral_candidate_br_min": round(rate, 1),
        "contrast_peak_interval_br_min": round(peak_rate, 1) if np.isfinite(peak_rate) else "",
        "first_half_br_min": round(half_rates[0], 1), "second_half_br_min": round(half_rates[1], 1),
        "tracking_fraction": round(float(coverage), 3),
        "peak_power_fraction": round(concentration, 3), "control_correlation": round(control_corr, 3),
    }
    return features, raw, centers[trim:-trim], cheeks
