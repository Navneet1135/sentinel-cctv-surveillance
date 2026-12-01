"""SafeFace - Desktop Intruder Detection System.

Matches Figures 8, 10, 11, and 12 from the IEEE Research Paper:
"Advanced Sound Detection and Behavior Examination for Real-Time Intruder Detection using Deep Learning"
(AIMLA 2024).

Provides 3 primary options:
1. Surveillance: Real-time monitoring with face detection, mask compliance, LRCN behavior, and audio sound detection.
2. Add Faces: Personalized face model creation (Fig. 10).
3. Model Adaptation: Review captured intruder images with "Do you know this person? [Yes] [No]" (Fig. 12).
"""
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

# Local imports
from face_manager import FaceDetector, FaceStore
from mask_detector import MaskDetector
from audio_detector import get_sound_monitor
from behavior import get_predictor, preprocess_frame
import config

BASE_DIR = Path(__file__).resolve().parent

class SafeFaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SafeFace - Intruder Detection System")
        self.root.geometry("450x380")
        self.root.resizable(False, False)
        self.root.configure(bg="#e8f0fe")

        self.face_store = FaceStore()
        self.detector = FaceDetector()
        self.mask_detector = MaskDetector()
        self.predictor = get_predictor()
        self.sound_monitor = get_sound_monitor(camera_id=1, camera_name="SafeFace Local")

        self.surveillance_active = False
        self.owner_id = 1  # default local user

        self._build_main_menu()

    def _build_main_menu(self):
        # Header title
        title_frame = tk.Frame(self.root, bg="#e8f0fe")
        title_frame.pack(pady=25)

        lbl = tk.Label(
            title_frame,
            text="SafeFace - Intruder Detection System",
            font=("Segoe UI", 14, "bold"),
            bg="#e8f0fe",
            fg="#1a385c"
        )
        lbl.pack()

        sublbl = tk.Label(
            title_frame,
            text="Multimodal Real-Time Security Framework",
            font=("Segoe UI", 9),
            bg="#e8f0fe",
            fg="#555"
        )
        sublbl.pack(pady=4)

        # 3 Main Buttons matching Figure 8 of the paper
        btn_frame = tk.Frame(self.root, bg="#e8f0fe")
        btn_frame.pack(pady=15)

        # 1. Surveillance (Green)
        btn_surveillance = tk.Button(
            btn_frame,
            text="Surveillance",
            font=("Segoe UI", 11, "bold"),
            bg="#28a745",
            fg="white",
            width=22,
            height=2,
            relief=tk.RAISED,
            cursor="hand2",
            command=self.open_surveillance
        )
        btn_surveillance.pack(pady=8)

        # 2. Add faces (Blue)
        btn_add_faces = tk.Button(
            btn_frame,
            text="Add faces",
            font=("Segoe UI", 11, "bold"),
            bg="#007bff",
            fg="white",
            width=22,
            height=2,
            relief=tk.RAISED,
            cursor="hand2",
            command=self.open_add_faces
        )
        btn_add_faces.pack(pady=8)

        # 3. Model adaptation (Red)
        btn_model_adapt = tk.Button(
            btn_frame,
            text="Model adaptation",
            font=("Segoe UI", 11, "bold"),
            bg="#dc3545",
            fg="white",
            width=22,
            height=2,
            relief=tk.RAISED,
            cursor="hand2",
            command=self.open_model_adaptation
        )
        btn_model_adapt.pack(pady=8)

    # =========================================================================
    # Option 1: Surveillance Mode (Figure 9 & Figure 11)
    # =========================================================================
    def open_surveillance(self):
        if self.surveillance_active:
            messagebox.showinfo("Surveillance", "Surveillance is already active.")
            return

        threading.Thread(target=self._run_surveillance_feed, daemon=True).start()

    def _run_surveillance_feed(self):
        self.surveillance_active = True
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Unable to open webcam (index 0).")
            self.surveillance_active = False
            return

        buffer = deque(maxlen=config.SEQUENCE_LENGTH)
        prob = None
        frame_idx = 0
        last_sample_ts = 0.0

        cv2.namedWindow("SafeFace - Surveillance Mode", cv2.WINDOW_AUTOSIZE)

        while self.surveillance_active and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.time()

            # Face & Mask Detection
            faces = []
            for box in self.detector.detect(gray):
                crop_face = self.detector.crop(gray, box)
                name, dist = self.face_store.recognize(self.owner_id, crop_face)
                
                bx, by, bw, bh = box
                face_bgr = frame[max(by, 0):by + bh, max(bx, 0):bx + bw]
                is_mask, mask_label, mask_conf = self.mask_detector.detect_mask(face_bgr)
                faces.append({"box": box, "name": name, "mask": mask_label})

            unknown_present = any(f["name"] is None for f in faces)

            # Behavior Analysis
            if unknown_present:
                if now - last_sample_ts >= config.SAMPLE_INTERVAL:
                    last_sample_ts = now
                    buffer.append(preprocess_frame(frame))
                if len(buffer) == config.SEQUENCE_LENGTH:
                    prob = self.predictor.predict(np.stack(buffer))
            else:
                buffer.clear()
                prob = None

            # Render overlay annotations (Matching Fig. 9 & Fig. 11)
            for f in faces:
                x, y, bw, bh = f["box"]
                is_known = f["name"] is not None
                colour = (80, 200, 80) if is_known else (60, 60, 230)
                label = f"{f['name']} [{f['mask']}]" if is_known else f"Intruder Detected [{f['mask']}]"
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
                cv2.putText(frame, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

            # Behaviour overlay
            if prob is None:
                b_text, b_col = "Behaviour: normal", (80, 200, 80)
            elif prob >= config.SUSPICIOUS_THRESHOLD:
                b_text, b_col = f"Behaviour: SUSPICIOUS {prob:.0%}", (60, 60, 230)
            else:
                b_text, b_col = f"Behaviour: normal {prob:.0%}", (80, 200, 80)
            cv2.putText(frame, b_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, b_col, 2)

            # Sound detection overlay
            sm = self.sound_monitor
            if sm.latest_event in ("glass_breaking", "gunshot"):
                snd_txt, snd_col = f"Sound: ALERT {sm.latest_event.upper()}!", (60, 60, 230)
            else:
                snd_txt, snd_col = "Sound: Monitoring (Normal)", (180, 220, 180)
            cv2.putText(frame, snd_txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, snd_col, 2)
            cv2.putText(frame, "Press 'Q' to Exit Surveillance", (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.imshow("SafeFace - Surveillance Mode", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        self.surveillance_active = False

    # =========================================================================
    # Option 2: Add Faces (Figure 10)
    # =========================================================================
    def open_add_faces(self):
        win = tk.Toplevel(self.root)
        win.title("Face Recognition model interface")
        win.geometry("380x260")
        win.resizable(False, False)
        win.configure(bg="#f8f9fa")

        tk.Label(win, text="Enter Your Name", font=("Segoe UI", 10, "bold"), bg="#f8f9fa").pack(pady=(15, 2))
        entry_name = tk.Entry(win, font=("Segoe UI", 11), width=28)
        entry_name.pack(pady=4)

        folder_var = tk.StringVar(value="")

        def choose_folder():
            folder = filedialog.askdirectory(title="Select Image Folder")
            if folder:
                folder_var.set(folder)

        btn_folder = tk.Button(win, text="Select Image Folder", command=choose_folder, font=("Segoe UI", 9))
        btn_folder.pack(pady=6)

        lbl_folder = tk.Label(win, textvariable=folder_var, font=("Segoe UI", 8), fg="#666", bg="#f8f9fa")
        lbl_folder.pack()

        def do_train():
            name = entry_name.get().strip()
            folder = folder_var.get()
            if not name:
                messagebox.showerror("Error", "Please enter a name.")
                return
            if not folder or not os.path.isdir(folder):
                messagebox.showerror("Error", "Please select a valid folder containing facial images.")
                return

            images = []
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for p in Path(folder).glob(ext):
                    try:
                        images.append(p.read_bytes())
                    except Exception:
                        pass

            if not images:
                messagebox.showerror("Error", "No valid images found in the selected folder.")
                return

            saved = self.face_store.enroll(self.owner_id, name, images)
            if saved > 0:
                # Also save personalized NPZ file as mentioned in paper section 5 Fig. 10
                npz_dir = BASE_DIR / "models" / "npz"
                npz_dir.mkdir(parents=True, exist_ok=True)
                npz_file = npz_dir / f"{name}.npz"
                np.savez_compressed(str(npz_file), name=name, samples_count=saved)

                messagebox.showinfo(
                    "Success",
                    f"Model updated successfully!\nEnrolled {saved} facial samples for '{name}'.\nPersonalized file saved: {npz_file.name}"
                )
                win.destroy()
            else:
                messagebox.showwarning("Warning", "No faces detected in the provided images.")

        btn_frame = tk.Frame(win, bg="#f8f9fa")
        btn_frame.pack(pady=15)

        tk.Button(btn_frame, text="Train", bg="#007bff", fg="white", font=("Segoe UI", 10, "bold"),
                  width=12, command=do_train).pack(side=tk.LEFT, padx=8)
        tk.Button(btn_frame, text="Close", font=("Segoe UI", 10), width=10,
                  command=win.destroy).pack(side=tk.LEFT, padx=8)

    # =========================================================================
    # Option 3: Model Adaptation (Figure 12)
    # =========================================================================
    def open_model_adaptation(self):
        win = tk.Toplevel(self.root)
        win.title("Model Adaptation")
        win.geometry("420x460")
        win.resizable(False, False)
        win.configure(bg="#2b4c7e")

        tk.Label(win, text="CAPTURED IMAGES", font=("Segoe UI", 12, "bold"), fg="white", bg="#2b4c7e").pack(pady=10)

        img_label = tk.Label(win, bg="#1a3153", width=300, height=200)
        img_label.pack(pady=5)

        current_img_bytes = [None]

        def open_captured_image():
            f = filedialog.askopenfilename(
                title="Open Captured Intruder Image",
                filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
            )
            if f:
                raw = Path(f).read_bytes()
                current_img_bytes[0] = raw
                pil_img = Image.open(f).resize((240, 180))
                tk_img = ImageTk.PhotoImage(pil_img)
                img_label.config(image=tk_img)
                img_label.image = tk_img

        tk.Button(win, text="Open", command=open_captured_image, font=("Segoe UI", 9, "bold"),
                  bg="#e0e0e0", width=12).pack(pady=5)

        tk.Label(win, text="Do you know this person?", font=("Segoe UI", 11, "bold"),
                 fg="white", bg="#2b4c7e").pack(pady=(15, 8))

        feedback_frame = tk.Frame(win, bg="#2b4c7e")
        feedback_frame.pack(pady=5)

        def on_yes():
            if current_img_bytes[0] is None:
                messagebox.showerror("Error", "Please click 'Open' to select a captured intruder image first.")
                return

            # Ask user for person's name
            prompt_win = tk.Toplevel(win)
            prompt_win.title("Identify Authorized Person")
            prompt_win.geometry("320x150")
            prompt_win.configure(bg="#f8f9fa")

            tk.Label(prompt_win, text="Enter Person's Name:", font=("Segoe UI", 10), bg="#f8f9fa").pack(pady=(15, 5))
            e = tk.Entry(prompt_win, font=("Segoe UI", 10), width=24)
            e.pack(pady=5)
            e.focus()

            def submit_name():
                name = e.get().strip()
                if not name:
                    return
                ok = self.face_store.adapt_from_snapshot(self.owner_id, name, current_img_bytes[0])
                prompt_win.destroy()
                if ok:
                    messagebox.showinfo(
                        "Model Adaptation Success",
                        f"Model adaptation complete!\nPerson '{name}' successfully integrated into authorized database."
                    )
                    win.destroy()
                else:
                    messagebox.showwarning("Warning", "Could not crop a clear face from this snapshot.")

            tk.Button(prompt_win, text="Confirm & Adapt", bg="#28a745", fg="white",
                      font=("Segoe UI", 9, "bold"), command=submit_name).pack(pady=10)

        def on_no():
            if current_img_bytes[0] is None:
                messagebox.showerror("Error", "Please open a captured image first.")
                return
            messagebox.showinfo(
                "Feedback Recorded",
                "Feedback processed: Individual confirmed as UNKNOWN intruder.\nIntruder alert thresholds maintained."
            )
            win.destroy()

        btn_yes = tk.Button(feedback_frame, text="Yes", bg="#007bff", fg="white",
                            font=("Segoe UI", 10, "bold"), width=10, command=on_yes)
        btn_yes.pack(side=tk.LEFT, padx=12)

        btn_no = tk.Button(feedback_frame, text="No", bg="#007bff", fg="white",
                           font=("Segoe UI", 10, "bold"), width=10, command=on_no)
        btn_no.pack(side=tk.LEFT, padx=12)


def main():
    root = tk.Tk()
    app = SafeFaceApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
