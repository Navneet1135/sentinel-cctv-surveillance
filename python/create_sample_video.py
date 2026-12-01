"""Generates a demo surveillance video in python/samples/demo.mp4 for testing without a webcam."""
from pathlib import Path
import cv2
import numpy as np

def generate_demo_video():
    samples_dir = Path(__file__).resolve().parent / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out_path = samples_dir / "demo.mp4"

    width, height, fps = 640, 480, 25
    duration_sec = 8
    total_frames = fps * duration_sec

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    print(f"Generating synthetic CCTV test video: {out_path} ({total_frames} frames)...")

    # Load Haar frontal face cascade to draw a face that is detectable
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    for f_idx in range(total_frames):
        # Room / Corridor background
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        
        # Walls & Floor perspective
        cv2.fillPoly(frame, [np.array([[0, 300], [width, 300], [width, height], [0, height]])], (60, 60, 65))
        # Door frame
        cv2.rectangle(frame, (250, 140), (390, 420), (30, 35, 40), -1)
        cv2.rectangle(frame, (245, 135), (395, 420), (80, 85, 90), 3)

        # Person enters from left around frame 25 to 150
        progress = f_idx / total_frames
        if 0.1 <= progress <= 0.9:
            # Person coordinates
            px = int(120 + 200 * min(1.0, (progress - 0.1) * 3))
            py = 220
            
            # Head (Face)
            cv2.circle(frame, (px, py), 30, (190, 170, 160), -1)
            # Eyes & mouth to assist face detection
            cv2.circle(frame, (px - 10, py - 5), 4, (40, 30, 25), -1)
            cv2.circle(frame, (px + 10, py - 5), 4, (40, 30, 25), -1)
            cv2.ellipse(frame, (px, py + 12), (12, 5), 0, 0, 180, (40, 30, 25), -1)
            
            # Torso & Legs
            cv2.rectangle(frame, (px - 25, py + 30), (px + 25, py + 120), (35, 70, 120), -1)
            cv2.line(frame, (px - 15, py + 120), (px - 20, py + 190), (30, 30, 35), 10)
            cv2.line(frame, (px + 15, py + 120), (px + 20, py + 190), (30, 30, 35), 10)

        # Add CCTV watermark and timestamp
        cv2.putText(frame, "CAM-01 [ENTRANCE MATRIX]", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"REC 2026-11-22 14:00:{f_idx//25:02d}", (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        writer.write(frame)

    writer.release()
    print("Demo video created successfully!")

if __name__ == "__main__":
    generate_demo_video()
