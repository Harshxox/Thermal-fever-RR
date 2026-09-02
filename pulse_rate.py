"""
pulse_rate.py -- Experimental thermal pulse rate estimation from video.

Pipeline:
  1. Detect forehead ROI per frame (MediaPipe or fixed face bounding box)
  2. Extract mean pixel intensity in forehead region over time
  3. Z-score normalize intensity signal
  4. Butterworth bandpass filter: 0.8 - 3.0 Hz (48 - 180 bpm cardiac range)
  5. scipy peak detection / FFT spectrum peak analysis -> pulse rate (BPM)

Honesty & Safety Disclaimer:
  - Experimental / unvalidated feature.
  - Superficial thermal pulse variation is orders of magnitude weaker than nasal airflow.
  - Output MUST be labeled 'Experimental — Unvalidated' in the UI.
"""

import cv2
import numpy as np
import traceback

try:
    from scipy.signal import butter, filtfilt, find_peaks
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

def estimate_pulse_rate(video_path, debug=False):
    """Extract thermal pulse rate from a video file.
    
    Returns:
        dict with:
            - pulse_rate_bpm: float or None
            - total_beats: int or None
            - confidence: str ("low", "experimental", "failed")
            - note: str
            - status_label: "Experimental — Unvalidated"
    """
    if not HAS_SCIPY:
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": "scipy is required for pulse rate estimation",
            "status_label": "Experimental — Unvalidated"
        }
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": f"Could not open video: {video_path}",
            "status_label": "Experimental — Unvalidated"
        }
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps <= 0 or total_frames <= 0:
        cap.release()
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": "Invalid video metadata",
            "status_label": "Experimental — Unvalidated"
        }
        
    duration = total_frames / fps
    if duration < 5.0:
        cap.release()
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": "Video duration too short for pulse analysis (min 5s required)",
            "status_label": "Experimental — Unvalidated"
        }
        
    # Extract forehead ROI intensity per frame
    forehead_intensities = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
            
        # Segment warm face region
        min_val, max_val, _, _ = cv2.minMaxLoc(gray)
        thresh = min_val + (max_val - min_val) * 0.6
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            
            # Forehead ROI: top 5% - 22% of face box, 25% - 75% width
            fh_y1 = y + int(h * 0.05)
            fh_y2 = y + int(h * 0.22)
            fh_x1 = x + int(w * 0.25)
            fh_x2 = x + int(w * 0.75)
            
            fh_roi = gray[max(0, fh_y1):min(frame_h, fh_y2), max(0, fh_x1):min(frame_w, fh_x2)]
            if fh_roi.size > 0:
                forehead_intensities.append(float(np.mean(fh_roi)))
            else:
                if forehead_intensities:
                    forehead_intensities.append(forehead_intensities[-1])
                else:
                    forehead_intensities.append(0.0)
        else:
            if forehead_intensities:
                forehead_intensities.append(forehead_intensities[-1])
            else:
                forehead_intensities.append(0.0)
                
    cap.release()
    
    if len(forehead_intensities) < 10:
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": "Failed to track forehead ROI across frames",
            "status_label": "Experimental — Unvalidated"
        }
        
    signal = np.array(forehead_intensities, dtype=np.float64)
    std_val = np.std(signal)
    if std_val < 1e-6:
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": "No intensity variation detected in forehead ROI",
            "status_label": "Experimental — Unvalidated"
        }
        
    signal_norm = (signal - np.mean(signal)) / std_val
    
    # Bandpass filter for cardiac rate: 0.8 Hz to 3.0 Hz (48 - 180 bpm)
    nyquist = fps / 2.0
    low_hz = 0.8
    high_hz = min(3.0, nyquist * 0.95)
    
    if nyquist <= low_hz:
        return {
            "pulse_rate_bpm": None,
            "confidence": "failed",
            "error": f"FPS ({fps:.1f}) is too low for pulse analysis (Nyquist limit)",
            "status_label": "Experimental — Unvalidated"
        }
        
    b, a = butter(3, [low_hz / nyquist, high_hz / nyquist], btype='band')
    filtered = filtfilt(b, a, signal_norm)
    
    # Peak detection (min distance: 0.33s = max 180 bpm)
    min_dist = max(int(fps * 0.33), 1)
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=0.1)
    
    # Minimum duration and beat detection thresholds
    MIN_BEATS_FOR_PULSE = 6
    MIN_DURATION_FOR_PULSE = 8.0
    
    pulse_bpm = None
    confidence = "failed"
    
    if len(peaks) >= MIN_BEATS_FOR_PULSE and duration >= MIN_DURATION_FOR_PULSE:
        first_peak = peaks[0] / fps
        last_peak = peaks[-1] / fps
        time_span = last_peak - first_peak
        if time_span > 0:
            pulse_bpm = round((len(peaks) - 1) / time_span * 60.0, 1)
        else:
            pulse_bpm = round(len(peaks) / duration * 60.0, 1)
        confidence = "experimental"
    elif duration >= MIN_DURATION_FOR_PULSE:
        # Fallback to FFT peak only if video has enough temporal duration
        freqs = np.fft.rfftfreq(len(filtered), d=1.0/fps)
        fft_mag = np.abs(np.fft.rfft(filtered))
        # Mask out frequencies outside [0.8, 3.0] Hz
        valid_idx = (freqs >= 0.8) & (freqs <= 3.0)
        if np.any(valid_idx):
            peak_freq = freqs[valid_idx][np.argmax(fft_mag[valid_idx])]
            pulse_bpm = round(peak_freq * 60.0, 1)
            confidence = "experimental (low confidence FFT)"
        else:
            pulse_bpm = None
            confidence = "failed"
    else:
        pulse_bpm = None
        confidence = "insufficient_signal"
            
    return {
        "pulse_rate_bpm": pulse_bpm,
        "total_beats": len(peaks) if len(peaks) >= 2 else None,
        "confidence": "experimental",
        "note": "Experimental thermal blood flow estimation. NOT clinically validated.",
        "status_label": "Experimental — Unvalidated"
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(estimate_pulse_rate(sys.argv[1], debug=True))
