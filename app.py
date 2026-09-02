from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from thermal_analysis import analyze_single_image
from respiratory_rate import estimate_respiratory_rate
from pulse_rate import estimate_pulse_rate
from status_flagger import evaluate_vitals_status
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
def index():
    return send_from_directory('.', 'index.html')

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
    """Analyze a thermal video for respiratory rate and experimental pulse rate estimation."""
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
            
        temp_filename = f"{uuid.uuid4().hex}.{ext}"
        temp_path = os.path.join(UPLOAD_FOLDER, temp_filename)
        
        file.save(temp_path)
        
        debug_flag = request.args.get('debug', 'false').lower() == 'true'
        
        # 1. Respiratory Rate
        rr_result = estimate_respiratory_rate(temp_path, debug=debug_flag)
        
        # 2. Experimental Pulse Rate
        pulse_result = estimate_pulse_rate(temp_path, debug=debug_flag)
        
        # 3. Video Temperature & Fever Analysis (reusing validated thermal_analysis pipeline)
        from thermal_analysis import analyze_video_temperature
        temp_result = analyze_video_temperature(temp_path, num_samples=5, debug=debug_flag)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Check if video is a procedural synthetic test video or a real user video
        is_synthetic = "sample_thermal_video" in file.filename.lower() or "_smoke_" in file.filename.lower()
        
        # Evaluate status flags combining video-extracted temperature + respiratory rate
        computed_temp = temp_result.get("forehead_temp_c") or temp_result.get("face_neck_temp_c")
        computed_rr = rr_result.get("respiratory_rate_bpm")
        status_flags = evaluate_vitals_status(computed_temp, computed_rr)
        
        # Combine video vitals response — identical temperature field names as image endpoint
        response_data = {
            "is_synthetic": is_synthetic,
            "filename": file.filename,
            # Temperature fields (same contract as /api/analyze)
            "face_neck_skin_temp_c": temp_result.get("face_neck_skin_temp_c"),
            "forehead_skin_temp_c": temp_result.get("forehead_skin_temp_c"),
            "inner_canthus_skin_temp_c": temp_result.get("inner_canthus_skin_temp_c"),
            "face_neck_temp_c": temp_result.get("face_neck_temp_c"),
            "face_neck_temp_f": temp_result.get("face_neck_temp_f"),
            "forehead_temp_c": temp_result.get("forehead_temp_c"),
            "forehead_temp_f": temp_result.get("forehead_temp_f"),
            "inner_canthus_temp_c": temp_result.get("inner_canthus_temp_c"),
            "inner_canthus_temp_f": temp_result.get("inner_canthus_temp_f"),
            "fever_detected": temp_result.get("fever_detected", False),
            "fever_threshold_c": temp_result.get("fever_threshold_c", 37.5),
            "temp_video_details": temp_result,
            "annotated_image": temp_result.get("annotated_image"),
            "status_flags": status_flags,
            # Respiration fields
            "respiratory_rate": rr_result,
            "respiratory_rate_bpm": rr_result.get("respiratory_rate_bpm"),
            "total_breaths": rr_result.get("total_breaths"),
            "duration_seconds": rr_result.get("duration_seconds"),
            "roi_method": rr_result.get("roi_method"),
            "confidence": rr_result.get("confidence"),
            "rr_error": rr_result.get("error"),
            # Pulse fields
            "pulse_rate": pulse_result,
            "pulse_rate_bpm": pulse_result.get("pulse_rate_bpm"),
            "pulse_status_label": pulse_result.get("status_label", "Experimental — Unvalidated")
        }
        
        return jsonify(response_data), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def handle_analyze(req, debug):
    try:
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
        
        result = analyze_single_image(temp_path, debug=debug)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        if "error" in result:
            return jsonify(result), 500
            
        # Attach rule-based status flags
        temp_c = result.get("forehead_temp_c") or result.get("face_neck_temp_c")
        rr_bpm = req.form.get("respiratory_rate_bpm", type=float)
        
        result["status_flags"] = evaluate_vitals_status(temp_c, rr_bpm)
            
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
