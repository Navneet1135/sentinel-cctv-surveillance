"""Face Mask Compliance Detector.

Implements the mask detection capability described in:
"Advanced Sound Detection and Behavior Examination for Real-Time Intruder Detection using Deep Learning"
(Section 1, Section 2 Fig. 4, and Section 5 Fig. 9).

Classifies whether a detected face has a mask adhered properly or is unmasked.
"""
import logging
from pathlib import Path
import cv2
import numpy as np

log = logging.getLogger("mask_detector")

class MaskDetector:
    def __init__(self, model_path=None):
        self.model = None
        self.mouth_cascade = None
        
        # Try loading Haar mouth cascade as a visual verification detector
        mouth_path = cv2.data.haarcascades + "haarcascade_mcs_mouth.xml"
        if not Path(mouth_path).exists():
            # Alternative: haarcascade_smile.xml is standard in OpenCV distribution
            mouth_path = cv2.data.haarcascades + "haarcascade_smile.xml"
        if Path(mouth_path).exists():
            self.mouth_cascade = cv2.CascadeClassifier(mouth_path)

        # Try loading deep learning mask model if provided or present
        if model_path is None:
            default_path = Path(__file__).resolve().parent / "models" / "mask_detector.keras"
            if default_path.exists():
                model_path = default_path

        if model_path and Path(model_path).exists():
            try:
                from tensorflow.keras.models import load_model
                self.model = load_model(str(model_path))
                log.info("Loaded deep learning Mask Detector from %s", model_path)
            except Exception as e:
                log.warning("Could not load mask model (%s), using CV heuristic detector", e)

    def detect_mask(self, face_bgr):
        """
        Takes a cropped face image (BGR).
        Returns: (is_mask: bool, label: str, confidence: float)
        """
        if face_bgr is None or face_bgr.size == 0:
            return False, "No Mask", 0.0

        # If DL model is loaded:
        if self.model is not None:
            try:
                resized = cv2.resize(face_bgr, (128, 128))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                pred = self.model.predict(rgb[None, ...], verbose=0)[0]
                # Assuming index 0 = Mask, 1 = No Mask
                mask_prob = float(pred[0])
                is_mask = mask_prob >= 0.5
                conf = mask_prob if is_mask else (1.0 - mask_prob)
                return is_mask, "Mask" if is_mask else "No Mask", conf
            except Exception as e:
                log.error("Deep model inference failed: %s, falling back to CV detection", e)

        # Robust Computer Vision Multi-Cue Mask Detector:
        # Analyzes lower-half of face (mouth + nose region) vs upper-half (forehead/eyes)
        h, w = face_bgr.shape[:2]
        if h < 30 or w < 30:
            return False, "No Mask", 0.5

        lower_face = face_bgr[int(h * 0.5):h, int(w * 0.15):int(w * 0.85)]
        upper_face = face_bgr[int(h * 0.1):int(h * 0.45), int(w * 0.15):int(w * 0.85)]

        if lower_face.size == 0 or upper_face.size == 0:
            return False, "No Mask", 0.5

        # Cue 1: Mouth presence check
        mouth_detected = False
        if self.mouth_cascade is not None and not self.mouth_cascade.empty():
            gray_lower = cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
            gray_lower = cv2.equalizeHist(gray_lower)
            mouths = self.mouth_cascade.detectMultiScale(gray_lower, scaleFactor=1.3, minNeighbors=5, minSize=(15, 15))
            if len(mouths) > 0:
                mouth_detected = True

        # Cue 2: Skin color segmentation comparison between forehead and lower face
        # Skin in YCrCb: Cr in [133, 173], Cb in [77, 127]
        ycrcb_lower = cv2.cvtColor(lower_face, cv2.COLOR_BGR2YCrCb)
        ycrcb_upper = cv2.cvtColor(upper_face, cv2.COLOR_BGR2YCrCb)

        skin_mask_lower = cv2.inRange(ycrcb_lower, np.array([0, 133, 77]), np.array([255, 173, 127]))
        skin_mask_upper = cv2.inRange(ycrcb_upper, np.array([0, 133, 77]), np.array([255, 173, 127]))

        skin_ratio_lower = np.count_nonzero(skin_mask_lower) / skin_mask_lower.size
        skin_ratio_upper = np.count_nonzero(skin_mask_upper) / skin_mask_upper.size

        # Cue 3: Color distribution in HSV (masks are typically surgical blue, white, black, or grey)
        hsv_lower = cv2.cvtColor(lower_face, cv2.COLOR_BGR2HSV)
        # Blue mask range:
        blue_mask = cv2.inRange(hsv_lower, np.array([85, 40, 40]), np.array([135, 255, 255]))
        blue_ratio = np.count_nonzero(blue_mask) / blue_mask.size

        # White/light grey mask range (low saturation, high value):
        white_mask = cv2.inRange(hsv_lower, np.array([0, 0, 160]), np.array([180, 50, 255]))
        white_ratio = np.count_nonzero(white_mask) / white_mask.size

        # Dark/black mask range (low value):
        black_mask = cv2.inRange(hsv_lower, np.array([0, 0, 0]), np.array([180, 255, 60]))
        black_ratio = np.count_nonzero(black_mask) / black_mask.size

        mask_color_ratio = blue_ratio + white_ratio + black_ratio

        # Decision synthesis:
        # If mouth is clearly visible -> No Mask
        if mouth_detected and skin_ratio_lower > 0.45:
            conf = min(0.95, 0.6 + skin_ratio_lower * 0.35)
            return False, "No Mask", float(conf)

        # If lower face has significantly lower skin ratio than forehead and high mask color
        if (skin_ratio_lower < 0.30 and skin_ratio_upper > 0.35) or mask_color_ratio > 0.45:
            conf = min(0.96, 0.65 + mask_color_ratio * 0.3)
            return True, "Mask", float(conf)

        if skin_ratio_lower < 0.25:
            return True, "Mask", 0.82

        # Otherwise unmasked face
        conf = 0.70 + (skin_ratio_lower * 0.2)
        return False, "No Mask", float(min(conf, 0.95))
