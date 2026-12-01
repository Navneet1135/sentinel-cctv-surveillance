"""Calls from the AI service to the Spring Boot backend."""
import logging
import requests

import config

log = logging.getLogger("backend")
_HEADERS = {"X-API-Key": config.AI_API_KEY}


def send_heartbeat(camera_id, status):
    try:
        requests.post(f"{config.BACKEND_URL}/api/cameras/heartbeat",
                      json={"cameraId": camera_id, "status": status},
                      headers=_HEADERS, timeout=5)
    except requests.RequestException as e:
        log.warning("heartbeat failed for camera %s: %s", camera_id, e)


def send_alert(camera_id, alert_type, severity, message, confidence, jpeg_bytes):
    """Send an alert (with screenshot) to the backend. Returns True on success."""
    try:
        files = {"image": ("snapshot.jpg", jpeg_bytes, "image/jpeg")} if jpeg_bytes else None
        data = {"cameraId": camera_id, "alertType": alert_type, "severity": severity,
                "message": message, "confidence": f"{confidence:.4f}"}
        r = requests.post(f"{config.BACKEND_URL}/api/alerts", data=data, files=files,
                          headers=_HEADERS, timeout=15)
        r.raise_for_status()
        return True
    except requests.RequestException as e:
        log.error("could not deliver alert for camera %s: %s", camera_id, e)
        return False


def fetch_cameras():
    """Used at start-up so cameras survive a restart of this service."""
    r = requests.get(f"{config.BACKEND_URL}/api/cameras/internal", headers=_HEADERS, timeout=5)
    r.raise_for_status()
    return r.json()
