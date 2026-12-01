"""Face detection (Haar Cascade, as in the paper) and authorised-person recognition (LBPH).

Haar Cascade only finds *where* a face is. To decide whether the person is authorised or
unknown we compare the face with the faces enrolled by that user using an LBPH recogniser.
"""
import logging
import re
import shutil
import threading

import cv2
import numpy as np

import config

log = logging.getLogger("faces")
FACE_SIZE = 200
_NAME_RE = re.compile(r"^[A-Za-z0-9 _-]{1,40}$")


class FaceDetector:
    """Haar Cascade wrapper. Create one instance per camera thread (not thread-safe)."""

    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("Could not load Haar cascade from " + path)
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    def detect(self, gray):
        gray = cv2.equalizeHist(gray)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60))
        boxes = [tuple(int(v) for v in f) for f in faces]  # (x, y, w, h)
        return self._drop_nested(boxes)

    @staticmethod
    def _drop_nested(boxes):
        """Haar often reports a small false 'face' inside a real one (eye, nose...). Remove those."""
        keep = []
        for (x, y, w, h) in boxes:
            cx, cy = x + w / 2, y + h / 2
            nested = any(w2 * h2 > 1.5 * w * h and x2 <= cx <= x2 + w2 and y2 <= cy <= y2 + h2
                         for (x2, y2, w2, h2) in boxes)
            if not nested:
                keep.append((x, y, w, h))
        return keep

    def has_eyes(self, gray, box):
        """Second check for faces that are NOT recognised: real faces contain an eye."""
        x, y, w, h = box
        roi = gray[max(y, 0):y + int(h * 0.6), max(x, 0):x + w]
        if roi.size == 0:
            return False
        size = max(w // 12, 8)
        return len(self.eye_cascade.detectMultiScale(roi, 1.1, 4, minSize=(size, size))) >= 1

    @staticmethod
    def crop(gray, box):
        x, y, w, h = box
        face = gray[max(y, 0):y + h, max(x, 0):x + w]
        face = cv2.resize(face, (FACE_SIZE, FACE_SIZE))
        return cv2.equalizeHist(face)


class FaceStore:
    """Per-user database of authorised faces on disk + cached LBPH recognisers."""

    def __init__(self):
        self._lock = threading.RLock()
        self._models = {}  # owner_id -> (recognizer, {label: name})
        config.FACES_DIR.mkdir(parents=True, exist_ok=True)
        self._enroll_detector = FaceDetector()

    # ---------- storage ----------
    def _owner_dir(self, owner_id):
        return config.FACES_DIR / str(int(owner_id))

    @staticmethod
    def valid_name(name):
        return bool(name) and bool(_NAME_RE.match(name.strip()))

    def list_people(self, owner_id):
        d = self._owner_dir(owner_id)
        if not d.exists():
            return []
        return [{"name": p.name, "samples": len(list(p.glob("*.jpg")))}
                for p in sorted(d.iterdir()) if p.is_dir()]

    def enroll(self, owner_id, name, images):
        """images: list of raw image bytes. Returns number of face samples saved."""
        name = name.strip()
        if not self.valid_name(name):
            raise ValueError("Name may only contain letters, numbers, space, - and _ (max 40).")
        person_dir = self._owner_dir(owner_id) / name
        person_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(person_dir.glob("*.jpg")))
        saved = 0
        with self._lock:
            for raw in images:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                boxes = self._enroll_detector.detect(img)
                if not boxes:
                    continue
                box = max(boxes, key=lambda b: b[2] * b[3])  # largest face
                face = FaceDetector.crop(img, box)
                cv2.imwrite(str(person_dir / f"{existing + saved:03d}.jpg"), face)
                saved += 1
            if saved == 0 and existing == 0:
                shutil.rmtree(person_dir, ignore_errors=True)
            self._models.pop(int(owner_id), None)  # force retrain
        return saved

    def delete(self, owner_id, name):
        if not self.valid_name(name):
            return False
        person_dir = self._owner_dir(owner_id) / name.strip()
        with self._lock:
            if person_dir.exists():
                shutil.rmtree(person_dir, ignore_errors=True)
                self._models.pop(int(owner_id), None)
                return True
        return False

    def adapt_from_snapshot(self, owner_id, name, image_bytes):
        """Paper section 5 (Figure 12: Model Adaptation).
        Adapts the facial recognition model by enrolling a captured intruder snapshot
        confirmed by the user as authorized."""
        saved = self.enroll(owner_id, name, [image_bytes])
        return saved > 0

    # ---------- recognition ----------
    def _train(self, owner_id):
        faces, labels, names = [], [], {}
        for idx, person in enumerate(self.list_people(owner_id)):
            names[idx] = person["name"]
            for f in (self._owner_dir(owner_id) / person["name"]).glob("*.jpg"):
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                # light augmentation: mirror + brightness change -> more robust with few photos
                for variant in (img, cv2.flip(img, 1), cv2.convertScaleAbs(img, alpha=1.0, beta=25),
                                cv2.convertScaleAbs(img, alpha=1.0, beta=-25)):
                    faces.append(variant)
                    labels.append(idx)
        if not faces:
            return None
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.train(faces, np.array(labels))
        log.info("trained LBPH for owner %s: %d people, %d samples", owner_id, len(names), len(faces))
        return rec, names

    def recognize(self, owner_id, face_img):
        """Return (name | None, distance). None => UNKNOWN person."""
        owner_id = int(owner_id)
        with self._lock:
            if owner_id not in self._models:
                self._models[owner_id] = self._train(owner_id)
            model = self._models[owner_id]
            if model is None:
                return None, 999.0
            rec, names = model
            label, dist = rec.predict(face_img)
        if dist <= config.FACE_THRESHOLD:
            return names.get(label), float(dist)
        return None, float(dist)
