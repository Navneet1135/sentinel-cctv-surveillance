import app
import mask_detector
import audio_detector
import camera_worker
import behavior
import face_manager
import numpy as np

print("=" * 60)
print("ALL CORE MODULES AND PAPER ADDITIONS LOADED SUCCESSFULLY!")
print("Face Detection & Recognition:", face_manager.FaceDetector)
print("Mask Adherence Detection:", mask_detector.MaskDetector)
print("Acoustic Sound Detection:", audio_detector.AcousticClassifier)
print("Behavior Analysis Predictor:", behavior.get_predictor)

# Test Sound Detection with simulated glass breaking
sm = audio_detector.get_sound_monitor()
ev, conf = sm.simulate_audio_event("glass_breaking")
print(f"Acoustic Event Detection Test: Event='{ev}', Confidence={conf:.2%}")

# Test Mask Detection on simulated face array
md = mask_detector.MaskDetector()
dummy_face = np.full((120, 100, 3), 180, dtype=np.uint8) # skin color approximation
is_mask, label, m_conf = md.detect_mask(dummy_face)
print(f"Mask Detection Test: Label='{label}', Confidence={m_conf:.2%}")
print("=" * 60)
