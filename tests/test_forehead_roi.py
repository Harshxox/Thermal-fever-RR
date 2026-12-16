import io
import shutil
import subprocess

import cv2
import numpy as np
import pytest

import thermal_analysis as thermal
from app import app


def test_native_celsius_map_samples_only_forehead():
    raw = np.full((100, 160), 45, np.float32)
    x, y, r, b = thermal.patch_bounds(raw.shape, (.5, .25))
    raw[y:b, x:r] = 34.25
    raw[y, x] = 90  # A single hot pixel must not dominate the median.
    raw[y, x+1] = np.nan
    result = thermal.analyze_thermal_frame(raw, point=(.5, .25), encoding="celsius", debug=True)
    assert result["temperature_region"] == "forehead"
    assert result["forehead_skin_temp_c"] == 34.25
    assert result["temperature_status"] == "measured"
    assert result["images"]["forehead_mask"]
    assert result["fever_detected"] is None
    assert result["temperature_simulation"] is None


def test_display_simulation_uses_mean_without_setting_measured_temperature():
    frame = np.zeros((100, 160), np.uint8)
    point = (.5, .25)
    x, y, r, b = thermal.patch_bounds(frame.shape, point)
    frame[y:b, x] = 255
    result = thermal.analyze_thermal_frame(frame, point=point)
    expected = 31 + 7 / (r - x)
    assert result["temperature_simulation"] == {
        "forehead_c": round(expected, 2), "oral_c": round(.2507801808063477 * expected + 28.30811121687087, 2)}
    assert result["forehead_skin_temp_c"] is None
    assert result["fever_detected"] is None


def test_image_route_preserves_native_camera_counts():
    raw = np.full((120, 160), 30745, np.uint16)
    encoded = cv2.imencode(".png", raw)[1].tobytes()
    response = app.test_client().post("/api/analyze", data={
        "image": (io.BytesIO(encoded), "thermal.png"), "temperature_encoding": "centikelvin",
        "forehead_x": ".52", "forehead_y": ".24"})
    assert response.status_code == 200
    assert response.json["forehead_skin_temp_c"] == 34.30
    assert response.json["status_flags"]["temp_flag"] == "unknown"


def test_reject_declared_temperature_units_on_rendered_pixels():
    rendered = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()
    response = app.test_client().post("/api/analyze", data={
        "image": (io.BytesIO(rendered), "color.png"), "temperature_encoding": "centikelvin"})
    assert response.status_code == 400


@pytest.mark.parametrize("endpoint", ["/api/analyze", "/api/analyze/debug"])
def test_still_image_cannot_inherit_a_video_breathing_rate(endpoint):
    encoded = cv2.imencode(".png", np.full((90, 120), 30745, np.uint16))[1].tobytes()
    response = app.test_client().post(endpoint, data={
        "image": (io.BytesIO(encoded), "forehead.png"), "temperature_encoding": "centikelvin",
        "forehead_x": ".5", "forehead_y": ".3", "respiratory_rate_bpm": "26"})
    assert response.status_code == 200
    assert response.json["input_type"] == "image" and response.json["filename"] == "forehead.png"
    assert response.json["forehead_skin_temp_c"] == 34.30
    assert response.json["status_flags"]["rr_flag"] == "not_measured"
    assert response.json.get("respiratory_rate_bpm") is None
    assert response.json.get("rr_signal") is None


def test_old_dashboard_must_reload_before_it_can_mix_an_image_and_a_previous_video():
    client = app.test_client()
    headers = {"Referer": "http://localhost/", "Sec-Fetch-Dest": "empty"}
    body = cv2.imencode(".png", np.full((80, 80), 30745, np.uint16))[1].tobytes()
    def submit(**extra):
        return client.post("/api/analyze", headers=headers, data={
            "image": (io.BytesIO(body), "image.png"), "temperature_encoding": "centikelvin",
            "forehead_x": ".5", "forehead_y": ".3", **extra})
    assert submit().status_code == 409
    refreshed = submit(image_only="1")
    assert refreshed.status_code == 200
    assert refreshed.json["forehead_skin_temp_c"] == 34.30
    assert client.get("/image").cache_control.no_store


def test_translation_and_unrelated_frames():
    rng = np.random.default_rng(25)
    frame = rng.integers(0, 256, (180, 220, 3), np.uint8)
    other = np.roll(frame, (5, 9), axis=(0, 1))
    assert thermal.tracked_point(frame, other, (.5, .3)) == pytest.approx((.5+9/219, .3+5/179), abs=.005)
    assert thermal.tracked_point(frame, np.zeros_like(frame), (.5, .3)) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is needed for a native 16-bit video")
def test_native_temperature_video(tmp_path):
    rng = np.random.default_rng(31)
    data = rng.integers(29000, 30600, (100, 140), dtype=np.uint16)
    x, y, r, b = thermal.patch_bounds(data.shape, (.5, .3))
    data[y:b, x:r] = 30745
    clip = tmp_path / "camera.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray16le",
                    "-s", "140x100", "-r", "4", "-i", "-", "-c:v", "ffv1", str(clip)],
                   input=data.astype("<u2").tobytes()*16, check=True)
    result = thermal.analyze_video_temperature(clip, point=(.5, .3), encoding="centikelvin")
    assert result["temperature_status"] == "measured"
    assert result["forehead_skin_temp_c"] == 34.30
    assert result["usable_frames_count"] == 5
    assert result["forehead_signal_scope"] == "tracked_frames"
    assert result["forehead_reference_brightness"] is None


@pytest.mark.parametrize("marked", [True, False])
def test_reference_brightness_requires_a_marked_patch_when_tracking_fails(tmp_path, monkeypatch, marked):
    rng = np.random.default_rng(27)
    frame = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    path = tmp_path / "display.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 120))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(frame)
    writer.release()
    monkeypatch.setattr(thermal, "detect_forehead", lambda image: (.5, .3))
    monkeypatch.setattr(thermal, "tracked_point", lambda *args: None)
    result = thermal.analyze_video_temperature(path, point=(.5, .3) if marked else None)
    assert result["usable_frames_count"] == 0
    assert result["forehead_brightness"] is None
    assert result["forehead_brightness_range"] is None
    assert result["forehead_skin_temp_c"] is None
    assert result["forehead_signal_scope"] == ("reference_frame" if marked else None)
    assert result["temperature_simulation"] is None
    assert (result["forehead_reference_brightness"] is not None) == marked


def test_invalid_map_and_unlocalized_forehead(monkeypatch):
    monkeypatch.setattr(thermal, "detect_forehead", lambda frame: None)
    for image, point in [(np.zeros((100, 100), np.uint16), (.5, .3)),
                         (np.full((100, 100), 30745, np.uint16), None)]:
        result = thermal.analyze_thermal_frame(image, point=point, encoding="centikelvin")
        assert result["forehead_skin_temp_c"] is None
        assert result["temperature_status"] == "unavailable"


@pytest.mark.parametrize("tracked", [2, 3])
def test_short_video_requires_strict_tracking_majority(tmp_path, monkeypatch, tracked):
    point = (.5, .3)
    clip = tmp_path / "four.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 4, (80, 80))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((80, 80, 3), 100+i, np.uint8))
    writer.release()
    positions = iter([point] * tracked + [None] * (4-tracked))
    monkeypatch.setattr(thermal, "tracked_point", lambda *args: next(positions))
    result = thermal.analyze_video_temperature(clip, point=point)
    assert result["sampled_frames_count"] == 4 and result["usable_frames_count"] == tracked
    assert (result["temperature_simulation"] is not None) == (tracked == 3)
