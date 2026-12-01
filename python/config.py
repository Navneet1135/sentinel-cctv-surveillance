"""Central configuration (read from environment / .env)."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8080").rstrip("/")
AI_API_KEY = os.getenv("AI_API_KEY", "dev-ai-key-change-me")
JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-to-a-long-random-string-32chars-min")
PORT = int(os.getenv("PORT", "5000"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")]

FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "70"))
DETECT_EVERY = int(os.getenv("DETECT_EVERY", "3"))
SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "20"))
IMG_SIZE = 64  # paper: frames resized to 64x64
SAMPLE_INTERVAL = float(os.getenv("SAMPLE_INTERVAL", "0.2"))
SUSPICIOUS_THRESHOLD = float(os.getenv("SUSPICIOUS_THRESHOLD", "0.70"))
CONFIRM_WINDOWS = int(os.getenv("CONFIRM_WINDOWS", "2"))
ALERT_COOLDOWN = float(os.getenv("ALERT_COOLDOWN", "60"))
UNKNOWN_LOG_COOLDOWN = float(os.getenv("UNKNOWN_LOG_COOLDOWN", "120"))
USE_PERSON_DETECTOR = _bool("USE_PERSON_DETECTOR", True)
ENABLE_BEHAVIOR = _bool("ENABLE_BEHAVIOR", True)
ENABLE_MASK = _bool("ENABLE_MASK", True)
ENABLE_AUDIO = _bool("ENABLE_AUDIO", True)

MODEL_PATH = BASE_DIR / "models" / "lrcn.keras"
MASK_MODEL_PATH = BASE_DIR / "models" / "mask_detector.keras"
AUDIO_MODEL_PATH = BASE_DIR / "models" / "audio_classifier.keras"
FACES_DIR = BASE_DIR / "data" / "faces"
SAMPLES_DIR = BASE_DIR / "samples"
