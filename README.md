# Sentinel CCTV — Django + Python AI Surveillance Platform

> **Based on IEEE AIMLA 2024 Research Paper:**  
> *"Advanced Sound Detection and Behavior Examination for Real-Time Intruder Detection using Deep Learning"*

---

## 📁 Sequence / Folder Structure

The project has **3 clean, modular folders** exactly as requested:

```
cctv-django/
├── backend/                  ← DJANGO BACKEND (Replaces Java Spring Boot)
│   ├── config/               ← Django project settings, urls, wsgi
│   ├── surveillance/         ← Core App: Camera, Alert, AuthorizedPerson, DetectionSettings & AIModelArtifact Models
│   ├── manage.py             ← Django CLI
│   ├── create_admin.py       ← Setup default admin user
│   ├── db.sqlite3            ← Embedded database
│   └── requirements.txt
│
├── frontend/                 ← FRONTEND (HTML5 + CSS3 + Vanilla JavaScript)
│   ├── templates/            ← Jinja/Django Templates
│   │   ├── index.html        ← Main Real-Time Surveillance Matrix Dashboard
│   │   ├── login.html        ← Multi-User Login Screen
│   │   └── register.html     ← New Account Registration Screen
│   └── static/
│       ├── css/style.css     ← Cyber Dark Surveillance Theme
│       └── js/app.js         ← Real-Time Matrix, Streams, Face Enrolment & Alerts
│
├── python/                   ← COMPUTER VISION & AI MICROSERVICE (Port 5000)
│   ├── app.py                ← AI Service API & MJPEG Video Streaming
│   ├── camera_worker.py      ← OpenCV Multi-Camera Capture Thread
│   ├── face_manager.py       ← Haar Cascade Face Detection + LBPH Face Recognition
│   ├── mask_detector.py      ← Keras CNN + CV Multi-Cue Mask Compliance (Paper Sec 2.6)
│   ├── audio_detector.py     ← 128 Mel-Filter Bank + Keras CNN Acoustic Classifier (Paper Sec 2.15)
│   ├── behavior.py           ← LRCN (TimeDistributed CNN + LSTM) Predictor (Paper Sec 3)
│   ├── download_dataset.py   ← Downloads AIRTLab Surveillance MP4 Dataset
│   ├── train_lrcn.py         ← Trains LRCN Video Model & Generates Evaluation Plots
│   ├── train_auxiliary_models.py ← Trains Mask/Audio CNNs & Registers Models in Django ORM
│   ├── models/               ← Trained Keras Models (lrcn.keras, mask_detector.keras, audio_classifier.keras)
│   ├── safeface_gui.py       ← SafeFace Desktop Tkinter Application (Paper Fig 8, 10, 11)
│   ├── samples/demo.mp4      ← Bundled Test Surveillance Video
│   └── data/                 ← Isolated Face Enrolments & Alert Snapshots
│
├── setup.bat                 ← First-Time One-Click Setup
├── run_all.bat               ← Launch Backend + AI Service + Browser Together
├── run_backend.bat           ← Run Django Backend Standalone (Port 8000)
├── run_ai_service.bat        ← Run AI Service Standalone (Port 5000)
└── run_desktop_app.bat       ← Run SafeFace Desktop Tkinter App
```

---

## 🛠️ Issues Resolved

### 1. Camera Disconnect Fixed
* **Previously:** Disconnecting a camera triggered an authentication failure / 401 redirect, causing the user to get logged out while the camera remained undeleted in the database.
* **Now Fixed:** `DELETE /api/cameras/<id>` in Django is properly authenticated. The camera worker in the AI service is stopped, the camera is deleted from the database, and the frontend card is removed dynamically without logging the user out or reloading the page.

### 2. Multi-User Authentication & Isolation
* Each user has their own independent account.
* Register new accounts on `/register/` or log in on `/login/`.
* Cameras, threat alerts, and authorized face enrolments are strictly isolated per user (`Camera.objects.filter(user=request.user)`).
* User A sees only User A's cameras; User B sees only User B's cameras.

---

## 🚀 How to Run

### Step 1: Initial Setup (Run Once)
Double-click `setup.bat`. This will:
1. Verify Python & create virtual environment
2. Install dependencies (`django`, `opencv-contrib-python`, `flask`, etc.)
3. Run Django migrations and create the default admin account

### Step 2: Launch Platform
Double-click `run_all.bat`.
This starts both the AI service and Django backend, then opens your browser at:
👉 **`http://127.0.0.1:8000/`**

### Step 3: Default Login
* **Email:** `admin@cctv.local`
* **Password:** `admin123`
*(Or click "Register New Account" to create your own account)*

---

## 📹 Connecting Cameras in Dashboard

Click **"Connect New CCTV Stream"** and enter:
* **Webcam:** `0` (or `1`, `2`)
* **Bundled Demo Video:** `sample:demo.mp4`
* **IP Camera / RTSP:** `rtsp://username:password@ip:554/stream`
* **HTTP Stream:** `http://ip:port/video`

---

## 🔬 Research Paper (IEEE AIMLA 2024) Features Verified
1. **Haar Cascade Face Detection + LBPH Recognition (Sec 2.3 - 2.4):** Green box for authorized personnel, Red box for "UNKNOWN" intruders.
2. **Face Mask Compliance (Sec 2.6):** Multi-cue YCrCb & HSV skin segmentation detecting masked vs unmasked faces.
3. **128 Mel-Filter Bank Sound Detection (Sec 2.15):** Detects glass-shattering and gunshot acoustic frequencies. Test via the **"Test Glass Break"** button!
4. **Behavior LRCN Neural Analysis (Sec 3):** Temporal sequence evaluation detecting suspicious movement patterns.
5. **Model Adaptation (Figure 12):** Click any snapshot in the Security Threat Log → "Authorize" to add an unknown face into the authorized database on the fly!
