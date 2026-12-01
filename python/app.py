"""AI service for the Real-Time Intruder Detection System (Flask)."""
import logging
import threading
import time

from flask import Flask, Response, g, jsonify, request
from flask_cors import CORS

import backend_client
import config
from auth import service_required, user_required
from behavior import get_predictor
from camera_worker import CameraWorker
from face_manager import FaceStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
CORS(app, origins=config.CORS_ORIGINS)

faces = FaceStore()
workers = {}
workers_lock = threading.Lock()


def start_worker(camera_id, name, source, owner_id):
    worker = CameraWorker(camera_id, name, source, owner_id, faces)   # may raise ValueError
    with workers_lock:
        old = workers.pop(int(camera_id), None)
        if old:
            old.stop()
        workers[int(camera_id)] = worker
    worker.start()


# --------------------------------------------------------------------------- backend -> AI
@app.post("/register-camera")
@service_required
def register_camera():
    d = request.get_json(force=True, silent=True) or {}
    try:
        start_worker(d["cameraId"], d.get("cameraName", f"Camera {d['cameraId']}"),
                     d["streamUrl"], d["ownerId"])
    except (KeyError, ValueError) as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    return jsonify({"status": "success", "message": "Camera monitoring started"})


@app.delete("/remove-camera/<int:camera_id>")
@service_required
def remove_camera(camera_id):
    with workers_lock:
        worker = workers.pop(camera_id, None)
    if worker:
        worker.stop()
    return jsonify({"status": "success"})


@app.get("/health")
def health():
    predictor = get_predictor()
    return jsonify({
        "status": "online",
        "behavior_model": predictor.mode,
        "mask_model": "cnn-keras" if config.MASK_MODEL_PATH.exists() else "cv-heuristic",
        "audio_model": "mel128-cnn-keras" if config.AUDIO_MODEL_PATH.exists() else "mel128-dsp",
        "cameras": len(workers),
    })


@app.post("/settings")
@service_required
def update_settings():
    """Update live detection thresholds and module toggles from Django DetectionSettings."""
    d = request.get_json(force=True, silent=True) or {}
    if "suspiciousThreshold" in d:
        config.SUSPICIOUS_THRESHOLD = float(d["suspiciousThreshold"])
    if "faceConfidenceThreshold" in d:
        config.FACE_THRESHOLD = float(d["faceConfidenceThreshold"])
    if "alertCooldownSeconds" in d:
        config.ALERT_COOLDOWN = float(d["alertCooldownSeconds"])
    if "enableBehaviorDetection" in d:
        config.ENABLE_BEHAVIOR = bool(d["enableBehaviorDetection"])
    if "enableMaskDetection" in d:
        config.ENABLE_MASK = bool(d["enableMaskDetection"])
    if "enableAudioDetection" in d:
        config.ENABLE_AUDIO = bool(d["enableAudioDetection"])
    return jsonify({"status": "updated"})


# --------------------------------------------------------------------------- dashboard -> AI
@app.get("/stream/<int:camera_id>")
@user_required
def stream(camera_id):
    worker = workers.get(camera_id)
    if worker is None or worker.owner_id != g.user_id:
        return jsonify({"error": "camera not found"}), 404
    return Response(worker.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/faces")
@user_required
def list_faces():
    return jsonify(faces.list_people(g.user_id))


@app.post("/faces")
@user_required
def add_face():
    name = (request.form.get("name") or "").strip()
    if not faces.valid_name(name):
        return jsonify({"error": "Invalid name (letters, numbers, space, - and _ only)."}), 400
    images = [f.read() for f in request.files.getlist("images")]
    if not images:
        return jsonify({"error": "Upload at least one photo."}), 400
    saved = faces.enroll(g.user_id, name, images)
    if saved == 0:
        return jsonify({"error": "No face found in the uploaded photos. Use clear, front-facing photos."}), 422
    return jsonify({"name": name, "facesSaved": saved, "photosReceived": len(images)})


@app.delete("/faces/<name>")
@user_required
def delete_face(name):
    return jsonify({"deleted": faces.delete(g.user_id, name)})


# --------------------------------------------------------------------------- Model Adaptation & Sound API
@app.post("/adapt-face")
@user_required
def adapt_face():
    """Figure 12: Adapts face recognition from an alert image confirmed by user."""
    name = (request.form.get("name") or "").strip()
    if not faces.valid_name(name):
        return jsonify({"error": "Invalid name."}), 400
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image provided."}), 400
    ok = faces.adapt_from_snapshot(g.user_id, name, file.read())
    if not ok:
        return jsonify({"error": "No recognizable face found in the snapshot."}), 422
    return jsonify({"status": "success", "message": f"Model adapted: '{name}' added to authorized personnel."})


@app.post("/audio/test-event")
@service_required
def test_audio():
    """Trigger a simulated glass break or gunshot acoustic event for testing."""
    from audio_detector import get_sound_monitor
    event_type = request.args.get("event", "glass_breaking")
    sm = get_sound_monitor()
    ev, conf = sm.simulate_audio_event(event_type)
    return jsonify({"event": ev, "confidence": conf, "status": "alert_triggered"})


# --------------------------------------------------------------------------- start-up
def restore_cameras():
    """Re-start workers for cameras already stored in the backend database."""
    for attempt in range(30):
        try:
            for c in backend_client.fetch_cameras():
                try:
                    start_worker(c["cameraId"], c["cameraName"], c["streamUrl"], c["ownerId"])
                except ValueError as e:
                    log.warning("skip camera %s: %s", c.get("cameraId"), e)
            log.info("restored %d camera(s) from backend", len(workers))
            return
        except Exception as e:  # noqa: BLE001
            log.info("backend not ready (%s) - retry %d/30", e, attempt + 1)
            time.sleep(4)


if __name__ == "__main__":
    get_predictor()  # load model once at start-up
    threading.Thread(target=restore_cameras, daemon=True).start()
    app.run(host="0.0.0.0", port=config.PORT, threaded=True)
