import io
from types import SimpleNamespace

import numpy as np
import pytest

import app as service
import breathing
from breathing_signal import FS, HEIGHT, WIDTH


def patterned_clip(rate, seconds=48):
    rng = np.random.default_rng(42)
    texture = rng.integers(70, 150, size=(HEIGHT, WIDTH), dtype=np.uint8)
    frames = np.repeat(texture[None, :, :, None], round(seconds*FS), axis=0)
    frames = np.repeat(frames, 3, axis=3)
    cx, cy, r = WIDTH//2, HEIGHT//2, round(.05*WIDTH)
    for i, frame in enumerate(frames):
        patch = frame[cy-5:cy+6, cx-r:cx+r+1]
        signal = round(15*np.cos(2*np.pi*rate*i/(60*FS))) if rate else 0
        patch[:] = patch.astype(int) + signal
    return frames


@pytest.mark.parametrize("rate", [8, 16, 24])
def test_known_breathing_waveform(rate):
    rr = breathing.analyze_frames(patterned_clip(rate), (.5,.5,.05), "Manual selection")
    assert rr["respiratory_rate_bpm"] == pytest.approx(rate, abs=.3)
    assert rr["confidence"] == "usable"
    assert rr["total_breaths"] == len(rr["signal"]["peak_times_s"])
    assert rr["signal"]["time_s"][0] == 1.5
    assert rr["analyzed_seconds"] == len(rr["signal"]["filtered"])/FS


def test_flat_short_and_unlocalized_clips_do_not_gain_a_rate(monkeypatch):
    frames = patterned_clip(0, 12)
    flat = breathing.analyze_frames(frames, (.5,.5,.05), "Manual selection")
    short = breathing.analyze_frames(frames[:12], None, None)
    monkeypatch.setattr(breathing, "detect_nose", lambda frame: None)
    unknown = breathing.analyze_frames(frames, None, None)
    for result in (flat, short, unknown):
        assert result["respiratory_rate_bpm"] is None
        assert result["candidate_bpm"] is None
        assert result["error"] and result["roi_frame"]


def test_uncertain_rate_is_excluded_from_status_even_if_ridge_predicts(monkeypatch):
    monkeypatch.setattr(service, "estimate_breathing", lambda *a, **kw: {
        "confidence": "review", "respiratory_rate_bpm": None, "candidate_bpm": 14,
        "features": {"example": 1}, "signal": {"time_s": [1.5]}})
    monkeypatch.setattr(service, "ridge_comparison", lambda *a: {"bpm": 25, "evaluation":"test"})
    monkeypatch.setattr(service, "analyze_video_temperature", lambda *a, **kw: {})
    data = service.analyze_video_file("unused", "test.mp4")
    assert data["ml_respiratory_rate"]["predictions"]["Ridge"] == 25
    assert data["respiratory_rate_used_bpm"] is None
    assert data["status_flags"]["rr_flag"] == "not_measured"


def test_recording_labels_split_and_upload_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(breathing, "ROOT", tmp_path)
    for split in ("traning", "test"):
        folder = tmp_path / "video" / split
        folder.mkdir(parents=True)
        (folder / "person with pacer(8).mp4").write_bytes(split.encode())
    (tmp_path / "video" / "traning" / "FLIR_20261214_024424.mp4").touch()
    items = breathing.recordings()
    assert items["test/person with pacer(8).mp4"]["label_bpm"] is None
    assert items["training/FLIR_20261214_024424.mp4"]["label_bpm"] is None
    assert items["training/person with pacer(8).mp4"]["label_bpm"] == 8
    upload = tmp_path / "upload.mp4"
    upload.write_bytes(b"other")
    assert breathing.match_upload(upload, "person with pacer(8).mp4") is None
    upload.write_bytes(b"traning")
    assert breathing.match_upload(upload, "person with pacer(8).mp4")["split"] == "training"


@pytest.mark.parametrize("fields", [
    {"nose_x": ".5"}, {"nose_x":"nan", "nose_y":".5", "nose_radius":".05"},
    {"nose_x":".5", "nose_y":".5", "nose_radius":"0"},
])
def test_invalid_upload_region(fields):
    response = service.app.test_client().post("/api/analyze/video", data={
        **fields, "video": (io.BytesIO(b""), "clip.mp4")})
    assert response.status_code == 400


def test_dataset_path_is_a_catalog_lookup():
    assert service.app.test_client().post("/api/dataset/analyze/test/unknown.mp4").status_code == 404


@pytest.mark.parametrize(("field", "route", "extension"), [
    ("image", "/api/analyze", "png"), ("image", "/api/analyze/debug", "png"),
    ("video", "/api/analyze/video", "mp4")])
@pytest.mark.parametrize("payload", [b"", b"unreadable media"])
def test_invalid_media_returns_client_error(tmp_path, monkeypatch, field, route, extension, payload):
    monkeypatch.setattr(service, "UPLOAD_FOLDER", tmp_path)
    response = service.app.test_client().post(route, data={field: (io.BytesIO(payload), "bad." + extension)})
    assert response.status_code == 400 and response.json["error"]
    assert not list(tmp_path.iterdir())


def test_face_mesh_retries_inverted_view_only_after_a_miss(monkeypatch):
    import mediapipe as mp
    from unittest.mock import MagicMock
    mesh = MagicMock()
    monkeypatch.setattr(mp.solutions.face_mesh, "FaceMesh", mesh)
    points = [SimpleNamespace(x=.5, y=.4)] * 328
    hit = SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=points)])
    process = mesh.return_value.__enter__.return_value.process
    process.side_effect = [SimpleNamespace(multi_face_landmarks=None), hit, hit]
    frame = np.full((20, 20, 3), 100, np.uint8)
    assert breathing.detect_nose(frame) == (.5, .4, .018)
    assert np.all(process.call_args_list[1].args[0] == 155)
    assert breathing.detect_nose(frame) == (.5, .4, .018)
    assert process.call_count == 3
