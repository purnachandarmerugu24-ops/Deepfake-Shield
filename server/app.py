import os
import uuid
import json
import numpy as np
from flask import Flask, render_template, request, Response, jsonify
from werkzeug.utils import secure_filename
from logging.handlers import RotatingFileHandler
import logging
from analysis import analyze_audio_full, analyze_video_full, stream_audio_progress, stream_video_progress, get_transcript, letters_count

def _is_audio(name):
    n = name.lower()
    return n.endswith((".wav", ".mp3", ".ogg", ".m4a", ".aac", ".flac", ".webm"))

def _is_video(name):
    n = name.lower()
    return n.endswith((".mp4", ".avi", ".mov", ".mkv", ".webm"))
from ml.model import FakeDetector

base_dir = os.path.dirname(os.path.dirname(__file__))
tpl_dir = os.path.join(base_dir, "client", "templates")
static_dir = os.path.join(base_dir, "client", "static")

app = Flask(__name__, template_folder=tpl_dir, static_folder=static_dir)

UPLOAD_FOLDER = os.path.join(base_dir, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

UPLOADS = {}

logger = logging.getLogger("deepfake")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(os.path.join(base_dir, "logs.txt"), maxBytes=2_000_000, backupCount=3)
formatter = logging.Formatter("%(asctime)s | %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

def save_log(filename, risk, status, meta=None):
    entry = {"file": filename, "risk": int(risk), "status": status, "meta": meta or {}}
    logger.info(json.dumps(entry))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")

@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("file")
    if not file:
        return render_template("result.html", status="ERROR", score=0, alert="No file provided")
    filename = secure_filename(file.filename)
    fid = uuid.uuid4().hex
    saved_name = f"{fid}_{filename}"
    file_path = os.path.join(UPLOAD_FOLDER, saved_name)
    file.save(file_path)
    audio_score = 0.0
    video_score = 0.0
    if _is_audio(filename):
        s, stats = analyze_audio_full(file_path)
        audio_score = s
        meta = {"type": "audio", "stats": stats}
    elif _is_video(filename):
        s, stats = analyze_video_full(file_path)
        video_score = s
        meta = {"type": "video", "stats": stats}
    else:
        meta = {"type": "unknown"}
    final_risk = int(((audio_score * 0.5) + (video_score * 0.5)) * 100)
    if final_risk > 70:
        status = "FAKE DETECTED"
        alert = "🚨 High Risk Deepfake Scam Detected"
    elif final_risk > 40:
        status = "SUSPICIOUS"
        alert = "⚠ Medium Risk – Verification Required"
    else:
        status = "GENUINE"
        alert = "✅ Low Risk – Communication Safe"
    save_log(filename, final_risk, status, meta)
    return render_template("result.html", status=status, score=final_risk, alert=alert)

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/docs/dashboard")
def docs_dashboard():
    return render_template("docs_dashboard.html")

@app.route("/docs/audio")
def docs_audio():
    return render_template("docs_audio.html")

@app.route("/docs/video")
def docs_video():
    return render_template("docs_video.html")

@app.route("/docs/how")
def docs_how():
    return render_template("docs_how.html")

@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "no_file"}), 400
    filename = secure_filename(file.filename)
    fid = uuid.uuid4().hex
    saved_name = f"{fid}_{filename}"
    path = os.path.join(UPLOAD_FOLDER, saved_name)
    file.save(path)
    UPLOADS[fid] = {"path": path, "filename": filename}
    return jsonify({"id": fid, "filename": filename})

@app.route("/api/stream/<fid>")
def api_stream(fid):
    item = UPLOADS.get(fid)
    if not item:
        return jsonify({"error": "invalid_id"}), 404
    path = item["path"]
    filename = item["filename"]
    def gen():
        if _is_audio(filename):
            for msg in stream_audio_progress(path):
                yield f"data: {json.dumps({'mode':'audio', **msg})}\n\n"
        elif _is_video(filename):
            for msg in stream_video_progress(path):
                yield f"data: {json.dumps({'mode':'video', **msg})}\n\n"
        else:
            yield f"data: {json.dumps({'mode':'unknown','progress':100,'final_score':0.0})}\n\n"
    return Response(gen(), mimetype="text/event-stream")

@app.route("/api/report/<fid>")
def api_report(fid):
    item = UPLOADS.get(fid)
    if not item:
        return jsonify({"error": "invalid_id"}), 404
    path = item["path"]
    filename = item["filename"]
    det = FakeDetector()
    report = {"filename": filename}
    if _is_audio(filename):
        score, stats = det.predict_audio(path)
        transcript = get_transcript(path)
        report.update({
            "type": "audio",
            "score": int(score * 100),
            "stats": stats,
            "transcript": transcript,
            "letters_count": letters_count(transcript) if transcript else 0,
            "summary": "Audio analyzed with spectral and MFCC features; transcript available" if transcript else "Audio analyzed with features; transcript not available"
        })
        conf = _confidence_audio(stats, transcript)
        report["confidence"] = int(conf * 100)
        report["full_summary"] = _build_audio_summary(stats, transcript, score, conf)
    elif _is_video(filename):
        score, stats = det.predict_video(path)
        report.update({
            "type": "video",
            "score": int(score * 100),
            "stats": stats,
            "summary": "Video analyzed for blur, motion, faces, and color consistency"
        })
        conf = _confidence_video(stats)
        report["confidence"] = int(conf * 100)
        report["full_summary"] = _build_video_summary(stats, score, conf)
    else:
        report.update({"type": "unknown", "score": 0, "summary": "Unsupported file type"})
    pct = report.get("score", 0)
    if pct > 70:
        report["status"] = "FAKE DETECTED"
    elif pct > 40:
        report["status"] = "SUSPICIOUS"
    else:
        report["status"] = "GENUINE"
    return jsonify(report)

@app.route("/api/multimodal/<fid>")
def api_multimodal(fid):
    """Detailed multimodal analysis with all modalities"""
    item = UPLOADS.get(fid)
    if not item:
        return jsonify({"error": "invalid_id"}), 404
    
    path = item["path"]
    filename = item["filename"]
    
    # Only works for videos
    if not _is_video(filename):
        return jsonify({"error": "multimodal_video_only"}), 400
    
    det = FakeDetector(use_enhanced=True)
    
    try:
        # Get full multimodal prediction
        result = det.predict_multimodal(path)
        
        # Format for response
        final_score_pct = int(result['final_score'] * 100)
        
        if final_score_pct > 70:
            status = "FAKE DETECTED"
            alert = "🚨 High Risk Deepfake Detected"
        elif final_score_pct > 40:
            status = "SUSPICIOUS"
            alert = "⚠️ Medium Risk – Verification Required"
        else:
            status = "GENUINE"
            alert = "✅ Low Risk – Communication Safe"
        
        response = {
            "filename": filename,
            "status": status,
            "alert": alert,
            "final_score": final_score_pct,
            "confidence": int(result['confidence'] * 100),
            "model_version": result['model_version'],
            "modalities": {
                "audio": {
                    "score": int(result['audio_score'] * 100),
                    "weight": round(result['fusion_weights']['audio'], 3),
                    "stats": result['audio_stats']
                },
                "video": {
                    "score": int(result['video_score'] * 100),
                    "weight": round(result['fusion_weights']['video'], 3),
                    "stats": result['video_stats']
                },
                "lipsync": {
                    "score": int(result['lipsync_score'] * 100),
                    "weight": round(result['fusion_weights']['lipsync'], 3),
                    "stats": result['lipsync_stats']
                }
            }
        }
        
        save_log(filename, final_score_pct, status, {"multimodal": True, "model": result['model_version']})
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _confidence_audio(stats, transcript):
    d = float(stats.get("duration", 0) or 0)
    mf = float(stats.get("mfcc_mean", 0) or 0)
    z = float(stats.get("zcr_mean", 0) or 0)
    cen = float(stats.get("centroid_mean", 0) or 0)
    rol = float(stats.get("rolloff_mean", 0) or 0)
    chrvar = float(stats.get("chroma_var", 0) or 0)
    tlen = float(len(transcript)) if transcript else 0.0
    v = np.mean([
        min(mf / 120.0, 1.0),
        min(z * 5.0, 1.0),
        min(cen / 4000.0, 1.0),
        min(rol / 6000.0, 1.0),
        min(chrvar / 5.0, 1.0),
        min(tlen / 200.0, 1.0)
    ])
    w = 1.0 if d >= 3.0 else 0.5
    return max(0.0, min(v * w, 1.0))

def _confidence_video(stats):
    frames = float(stats.get("frames", 0) or 0)
    blur = float(stats.get("blur_mean", 0) or 0)
    faces = float(stats.get("faces_total", 0) or 0)
    ratio = float(stats.get("faces_frame_ratio", 0) or 0)
    hf = float(stats.get("hf_mean", 0) or 0)
    color = float(stats.get("color_diff_mean", 0) or 0)
    v = np.mean([
        min(blur / 150.0, 1.0),
        min(hf / 1e6, 1.0),
        min(color / 200.0, 1.0),
        min(ratio, 1.0),
        min(faces / 50.0, 1.0)
    ])
    w = 1.0 if frames >= 30 else 0.6
    return max(0.0, min(v * w, 1.0))

@app.route("/summary/<fid>")
def summary(fid):
    item = UPLOADS.get(fid)
    if not item:
        return render_template("result.html", status="ERROR", score=0, alert="Invalid ID")
    path = item["path"]
    filename = item["filename"]
    det = FakeDetector()
    if _is_audio(filename):
        score, stats = det.predict_audio(path)
        transcript = get_transcript(path)
        conf = _confidence_audio(stats, transcript)
        status = "GENUINE"
        pct = int(score * 100)
        if pct > 70: status = "FAKE DETECTED"
        elif pct > 40: status = "SUSPICIOUS"
        return render_template("summary.html",
                               fid=fid, filename=filename, type="audio",
                               score=pct, confidence=int(conf * 100),
                               status=status, stats=stats,
                               transcript=transcript,
                               full_summary=_build_audio_summary(stats, transcript, score, conf))
    elif _is_video(filename):
        score, stats = det.predict_video(path)
        conf = _confidence_video(stats)
        status = "GENUINE"
        pct = int(score * 100)
        if pct > 70: status = "FAKE DETECTED"
        elif pct > 40: status = "SUSPICIOUS"
        return render_template("summary.html",
                               fid=fid, filename=filename, type="video",
                               score=pct, confidence=int(conf * 100),
                               status=status, stats=stats,
                               transcript=None,
                               full_summary=_build_video_summary(stats, score, conf))
    else:
        return render_template("result.html", status="ERROR", score=0, alert="Unsupported type")

def _build_audio_summary(stats, transcript, score, conf):
    dur = stats.get("duration", 0)
    mfcc = stats.get("mfcc_mean", 0)
    zcr = stats.get("zcr_mean", 0)
    cen = stats.get("centroid_mean", 0)
    roll = stats.get("rolloff_mean", 0)
    chr = stats.get("chroma_var", 0)
    tlen = len(transcript) if transcript else 0
    parts = [
        f"Duration: {round(dur,2)}s",
        f"MFCC mean: {round(mfcc,2)}, ZCR mean: {round(zcr,4)}",
        f"Spectral centroid: {round(cen,2)}, rolloff: {round(roll,2)}",
        f"Chroma variance: {round(chr,3)}",
        f"Transcript letters: {tlen}",
        f"Risk score: {int(score*100)}%, Confidence: {int(conf*100)}%"
    ]
    return " | ".join(parts)

def _build_video_summary(stats, score, conf):
    frames = stats.get("frames", 0)
    blur = stats.get("blur_mean", 0)
    hf = stats.get("hf_mean", 0)
    color = stats.get("color_diff_mean", 0)
    faces = stats.get("faces_total", 0)
    ratio = stats.get("faces_frame_ratio", 0)
    parts = [
        f"Frames: {int(frames)}",
        f"Blur variance: {round(blur,2)}, HF energy: {round(hf,2)}",
        f"Color diff mean: {round(color,2)}",
        f"Faces total: {int(faces)}, face-frame ratio: {round(ratio,3)}",
        f"Risk score: {int(score*100)}%, Confidence: {int(conf*100)}%"
    ]
    return " | ".join(parts)
