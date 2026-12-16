from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from thermal_analysis import analyze_single_image, analyze_video_temperature, requested_forehead
from breathing import (ROOT, estimate_breathing, match_upload, recordings, requested_region,
                       ridge_comparison, ridge_model)
from status_flagger import evaluate_vitals_status
from breathing_validation import matched_rate, timed_counts, validation_summary
from rr_model import DATASET_DIR, list_dataset_videos, load_metrics
from pathlib import Path
from urllib.parse import urlsplit
import os
import uuid

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'webm', 'mkv'}

def _get_extension(filename):
    """Extract lowercase file extension from filename."""
    return filename.rsplit('.', 1)[1].lower() if '.' in filename else ''

@app.route('/', methods=['GET'])
@app.route('/index.html', methods=['GET'])
@app.route('/image', methods=['GET'])
def index():
    response = send_from_directory('.', 'index.html', conditional=False, etag=False)
    response.cache_control.no_store = True
    return response

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Thermal vital signs analysis service is running"}), 200

@app.route('/api/history', methods=['GET'])
def history():
    return jsonify([]), 200

@app.route('/api/analyze', methods=['POST'])
def analyze():
    return handle_analyze(request, debug=False)

@app.route('/api/analyze/debug', methods=['POST'])
def analyze_debug():
    return handle_analyze(request, debug=True)

@app.route('/api/analyze/video', methods=['POST'])
def analyze_video():
    """Analyze forehead display signal and breathing in a thermal video."""
    try:
        if 'video' not in request.files:
            return jsonify({"error": "No video file provided in request"}), 400
            
        file = request.files['video']
        if file.filename == '':
            return jsonify({"error": "No selected video file"}), 400
        
        ext = _get_extension(file.filename)
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            if ext in ALLOWED_IMAGE_EXTENSIONS:
                return jsonify({"error": f"Invalid file type: received an image file (.{ext}). Use the /api/analyze endpoint for image files, or upload a video (.mp4, .avi, .mov) to this endpoint."}), 400
            return jsonify({"error": f"Unsupported file type: .{ext}. Supported video formats: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}"}), 400
            
        try:
            region = requested_region(request.form)
            forehead = requested_forehead(request.form)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        temp_filename = f"{uuid.uuid4().hex}.{ext}"
        temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        file.save(temp_path)
        
        debug_flag = request.args.get('debug', 'false').lower() == 'true'
        try:
            item = match_upload(temp_path, file.filename)
            response_data = analyze_video_file(temp_path, file.filename, debug_flag, region=region, item=item,
                                               forehead=forehead, encoding=request.form.get("temperature_encoding", "display"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return jsonify(response_data), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/dataset/videos', methods=['GET'])
def dataset_videos():
    local = [{k: v for k, v in item.items() if k != "path"} for item in recordings().values()]
    legacy = [dict(v, id=v["filename"], split="legacy", reference_type="Notebook label")
              for v in list_dataset_videos()]
    return jsonify(local + legacy)


@app.route('/api/dataset/analyze/<path:name>', methods=['POST', 'GET'])
def analyze_dataset_video(name):
    known = recordings()
    item = known.get(name)
    if item is None:
        # Keep the original basename route for notebook clips and unique local basenames.
        matches = [v for v in known.values() if v["filename"] == name]
        if len(matches) == 1:
            item = matches[0]
        else:
            old = next((v for v in list_dataset_videos() if v["filename"] == name), None)
            if old:
                item = dict(old, path=Path(DATASET_DIR)/name, split="legacy", reference_type="Notebook label")
    if item is None:
        return jsonify(error="Unknown dataset recording."), 404
    try:
        region = requested_region(request.values)
        forehead = requested_forehead(request.values)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        result = analyze_video_file(item["path"], item["filename"], request.args.get("debug", "").lower() == "true",
                                    region=region, item=item, forehead=forehead,
                                    encoding=request.values.get("temperature_encoding", "display"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(result)


@app.route('/api/model/metrics', methods=['GET'])
def model_metrics():
    legacy = load_metrics() or {}
    result = {k: v for k, v in legacy.items() if k != "oof_predictions"}
    model = ridge_model()
    result["breathing"] = ({k: model[k] for k in ("n_videos", "n_participants", "metrics")}
                           if model else None)
    result["validation"] = validation_summary(ROOT / "research/breathing_results.csv",
                                              timed_counts(ROOT / "research/timed_breath_counts.csv"))
    return jsonify(result)


def analyze_video_file(video_path, filename, debug_flag=False, *, region=None, item=None, forehead=None, encoding="display"):
    recording = (item["path"].relative_to(ROOT).as_posix()
                 if item and item["split"] != "legacy" else None)
    rr_result = estimate_breathing(video_path, debug=debug_flag, region=region, recording=recording)
    rr_signal = rr_result.pop("signal", None)
    comparison = ridge_comparison(rr_result.get("features"), recording)
    ml_rr = {"available": comparison is not None,
             "predictions": {"Ridge": comparison["bpm"]} if comparison else {},
             "ridge": comparison, "ensemble_bpm": None, "features": rr_result.get("features")}

    temp_result = analyze_video_temperature(str(video_path), num_samples=5, debug=debug_flag,
                                            recording=recording, point=forehead, encoding=encoding)
    if temp_result.get("error") and rr_result.get("total_frames") is None:
        raise ValueError("No readable video frames. Choose a playable thermal video and try again.")

    # Synthetic test videos are labelled as such in the UI
    is_synthetic = "sample_thermal_video" in filename.lower() or "_smoke_" in filename.lower()

    computed_rr = rr_result.get("respiratory_rate_bpm")
    computed_temp = temp_result.get("forehead_temp_c")
    status_flags = evaluate_vitals_status(computed_temp, computed_rr)

    return {
        "input_type": "video",
        "is_synthetic": is_synthetic,
        "dataset_label_bpm": item["label_bpm"] if item else None,
        "reference_type": item["reference_type"] if item else None,
        "timed_reference_br_min": matched_rate(timed_counts(ROOT / "research/timed_breath_counts.csv"),
                                              recording, rr_result.get("analyzed_seconds")),
        "filename": filename,
        "temperature_region": "forehead",
        "temperature_status": temp_result.get("temperature_status", "unavailable"),
        "temperature_simulation": temp_result.get("temperature_simulation"),
        "forehead_brightness": temp_result.get("forehead_brightness"),
        "forehead_reference_brightness": temp_result.get("forehead_reference_brightness"),
        "forehead_signal_scope": temp_result.get("forehead_signal_scope"),
        "forehead_brightness_range": temp_result.get("forehead_brightness_range"),
        "forehead_skin_temp_c": temp_result.get("forehead_skin_temp_c"),
        "forehead_temp_c": temp_result.get("forehead_temp_c"),
        "forehead_temp_f": temp_result.get("forehead_temp_f"),
        "fever_detected": temp_result.get("fever_detected"),
        "temp_video_details": temp_result,
        "annotated_image": temp_result.get("annotated_image"),
        "status_flags": status_flags,
        # Respiration fields
        "respiratory_rate": rr_result,
        "respiratory_rate_bpm": computed_rr,
        "respiratory_rate_used_bpm": computed_rr,
        "ml_respiratory_rate": ml_rr,
        "rr_signal": rr_signal,
        "total_breaths": rr_result.get("total_breaths"),
        "duration_seconds": rr_result.get("duration_seconds"),
        "roi_method": rr_result.get("roi_method"),
        "confidence": rr_result.get("confidence"),
        "rr_category": rr_result.get("rr_category"),
        "rr_error": rr_result.get("error"),
    }

def handle_analyze(req, debug):
    try:
        # An older open dashboard can attach its last video result to a valid
        # image response. Give that page a reload message instead. Non-dashboard
        # API clients can keep using the existing multipart contract.
        referrer = urlsplit(req.referrer or "")
        from_dashboard = (referrer.netloc == req.host and referrer.path in ("/", "/index.html", "/image"))
        if from_dashboard and req.headers.get("Sec-Fetch-Dest") == "empty" and req.form.get("image_only") != "1":
            return jsonify(error=f"This dashboard tab is out of date. Open {req.host_url}image and select the image again."), 409
        if 'image' not in req.files:
            return jsonify({"error": "No image part in the request"}), 400
            
        file = req.files['image']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
        
        ext = _get_extension(file.filename)
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            if ext in ALLOWED_VIDEO_EXTENSIONS:
                return jsonify({"error": f"Invalid file type: received a video file (.{ext}). Use the /api/analyze/video endpoint for video files, or upload an image (.png, .jpg, .jpeg) to this endpoint."}), 400
            return jsonify({"error": f"Unsupported file type: .{ext}. Supported image formats: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}"}), 400
            
        temp_filename = f"{uuid.uuid4().hex}.{ext}"
        temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        
        file.save(temp_path)
        
        try:
            result = analyze_single_image(temp_path, debug=debug, point=requested_forehead(req.form),
                                          encoding=req.form.get("temperature_encoding", "display"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
        if "error" in result:
            return jsonify(result), 400
            
        # Attach rule-based status flags
        temp_c = result.get("forehead_temp_c")
        result.update(input_type="image", filename=file.filename, status_flags=evaluate_vitals_status(temp_c))
            
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify(error=str(e)), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify(error=str(e)), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5051, debug=True)
