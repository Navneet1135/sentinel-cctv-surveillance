"""Views and API endpoints for Sentinel CCTV Surveillance (Django)."""
import json
import logging
import os
import time
from pathlib import Path

import requests
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.http import (
    HttpResponse,
    HttpResponseForbidden,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt

from .models import Alert, AIModelArtifact, AuthorizedPerson, Camera, DetectionSettings

log = logging.getLogger("surveillance")
AI_SERVICE_URL = getattr(settings, "AI_SERVICE_URL", "http://127.0.0.1:5001")
AI_API_KEY = "dev-ai-key-change-me"
AI_HEADERS = {"X-API-Key": AI_API_KEY}


# ==============================================================================
# Web Page Views
# ==============================================================================

@login_required
def dashboard_view(request):
    """Main Surveillance Dashboard."""
    return render(request, "index.html", {
        "user_name": request.user.first_name or request.user.username,
        "user_email": request.user.email,
        "user_id": request.user.id,
    })


def login_view(request):
    """User Login Page."""
    if request.user.is_authenticated:
        return redirect("/")

    error = None
    if request.method == "POST":
        email_or_user = request.POST.get("email", "").strip()
        password = request.POST.get("password", "")

        # Try authenticate by username or email
        user = authenticate(request, username=email_or_user, password=password)
        if user is None and "@" in email_or_user:
            try:
                matched_user = User.objects.filter(email__iexact=email_or_user).first()
                if matched_user:
                    user = authenticate(request, username=matched_user.username, password=password)
            except Exception:
                user = None

        if user is not None:
            login(request, user)
            return redirect("/")
        else:
            error = "Invalid email/username or password."

    return render(request, "login.html", {"error": error})


def register_view(request):
    """User Registration Page."""
    if request.user.is_authenticated:
        return redirect("/")

    error = None
    if request.method == "POST":
        name = request.POST.get("name", "").strip()
        email = request.POST.get("email", "").strip().lower()
        password = request.POST.get("password", "")

        if not name or not email or not password:
            error = "All fields are required."
        elif User.objects.filter(email__iexact=email).exists():
            error = f"An account with email '{email}' already exists. Please login."
        else:
            # Generate a username based on email
            base_username = email.split("@")[0]
            username = base_username
            counter = 1
            while User.objects.filter(username=username).exists():
                username = f"{base_username}_{counter}"
                counter += 1

            new_user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=name
            )
            login(request, new_user)
            return redirect("/")

    return render(request, "register.html", {"error": error})


def logout_view(request):
    """Log out user and redirect to login."""
    logout(request)
    return redirect("/login/")


# ==============================================================================
# Authentication JSON API
# ==============================================================================

@csrf_exempt
def api_login(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    data = json.loads(request.body.decode("utf-8")) if request.body else request.POST
    email_or_user = (data.get("email") or data.get("username", "")).strip()
    password = data.get("password", "")

    user = authenticate(request, username=email_or_user, password=password)
    if user is None and "@" in email_or_user:
        matched = User.objects.filter(email__iexact=email_or_user).first()
        if matched:
            user = authenticate(request, username=matched.username, password=password)

    if user:
        login(request, user)
        return JsonResponse({
            "status": "success",
            "user": {
                "id": user.id,
                "username": user.username,
                "name": user.first_name or user.username,
                "email": user.email
            }
        })
    return JsonResponse({"error": "Invalid credentials"}, status=401)


@csrf_exempt
def api_register(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    data = json.loads(request.body.decode("utf-8")) if request.body else request.POST
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not name or not email or not password:
        return JsonResponse({"error": "All fields are required"}, status=400)

    if User.objects.filter(email__iexact=email).exists():
        return JsonResponse({"error": "Email already registered"}, status=400)

    base_username = email.split("@")[0]
    username = base_username
    counter = 1
    while User.objects.filter(username=username).exists():
        username = f"{base_username}_{counter}"
        counter += 1

    new_user = User.objects.create_user(
        username=username,
        email=email,
        password=password,
        first_name=name
    )
    login(request, new_user)
    return JsonResponse({
        "status": "success",
        "user": {
            "id": new_user.id,
            "username": new_user.username,
            "name": name,
            "email": email
        }
    })


@csrf_exempt
def api_logout(request):
    logout(request)
    return JsonResponse({"status": "success", "message": "Logged out"})


# ==============================================================================
# Camera Management API
# ==============================================================================

@csrf_exempt
def camera_list_create(request):
    """
    GET:  List cameras for logged-in user.
    POST: Connect new camera for logged-in user and notify AI service.
    """
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    if request.method == "GET":
        cams = Camera.objects.filter(user=request.user)
        return JsonResponse([c.to_dict() for c in cams], safe=False)

    if request.method == "POST":
        try:
            data = json.loads(request.body.decode("utf-8")) if request.body else request.POST
        except Exception:
            data = request.POST

        name = data.get("name") or data.get("cameraName") or "New Camera"
        stream_url = data.get("stream_url") or data.get("streamUrl", "").strip()

        if not stream_url:
            return JsonResponse({"error": "Stream URL is required (e.g., 0, sample:demo.mp4, rtsp://...)"}, status=400)

        # Create camera linked to current user
        cam = Camera.objects.create(
            user=request.user,
            name=name,
            stream_url=stream_url,
            status="ONLINE"
        )

        # Notify AI service to start video capture worker
        try:
            payload = {
                "cameraId": cam.id,
                "cameraName": cam.name,
                "streamUrl": cam.stream_url,
                "ownerId": request.user.id
            }
            res = requests.post(
                f"{AI_SERVICE_URL}/register-camera",
                json=payload,
                headers=AI_HEADERS,
                timeout=5
            )
            log.info("AI service registered camera %s: %s", cam.id, res.status_code)
        except Exception as e:
            log.warning("Could not contact AI service to start worker for camera %s: %s", cam.id, e)

        return JsonResponse(cam.to_dict(), status=201)

    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def camera_delete(request, camera_id):
    """
    DELETE: Disconnect and remove a camera for the logged-in user.
    DOES NOT LOG OUT THE USER!
    """
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    if request.method in ["DELETE", "POST"]:
        cam = get_object_or_404(Camera, id=camera_id, user=request.user)

        # 1. Notify AI service to stop worker thread
        try:
            requests.delete(
                f"{AI_SERVICE_URL}/remove-camera/{cam.id}",
                headers=AI_HEADERS,
                timeout=5
            )
        except Exception as e:
            log.warning("Failed to notify AI service to stop camera %s: %s", cam.id, e)

        # 2. Delete camera from database
        cam_id = cam.id
        cam.delete()

        # 3. Return clean JSON response
        return JsonResponse({
            "success": True,
            "status": "success",
            "message": f"Camera {cam_id} disconnected successfully",
            "deletedId": cam_id
        })

    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def camera_heartbeat(request):
    """Internal API: AI service updates camera status (ONLINE/OFFLINE)."""
    try:
        data = json.loads(request.body.decode("utf-8")) if request.body else request.POST
        camera_id = data.get("cameraId")
        status = data.get("status", "ONLINE")

        Camera.objects.filter(id=camera_id).update(status=status)
        return JsonResponse({"status": "received"})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=400)


def cameras_internal(request):
    """Internal API: AI service fetches all cameras at startup."""
    key = request.headers.get("X-API-Key", "")
    if key != AI_API_KEY and not request.user.is_staff:
        return HttpResponseForbidden("Forbidden")

    cams = Camera.objects.all()
    results = [
        {
            "cameraId": c.id,
            "cameraName": c.name,
            "streamUrl": c.stream_url,
            "ownerId": c.user.id
        }
        for c in cams
    ]
    return JsonResponse(results, safe=False)


# ==============================================================================
# Alerts Management API
# ==============================================================================

@csrf_exempt
def alert_list_create(request):
    """
    GET:  List threat alerts for the logged-in user.
    POST: Ingest alert from AI service (with optional snapshot).
    """
    if request.method == "GET":
        if not request.user.is_authenticated:
            return JsonResponse({"error": "Unauthorized"}, status=401)
        alerts = Alert.objects.filter(user=request.user)[:60]
        return JsonResponse([a.to_dict() for a in alerts], safe=False)

    if request.method == "POST":
        # Internal call from AI service
        camera_id = request.POST.get("cameraId")
        alert_type = request.POST.get("alertType", "Intruder Detected")
        severity = request.POST.get("severity", "critical")
        message = request.POST.get("message", "Acoustic or behavioral breach")
        confidence = float(request.POST.get("confidence", 0.0))

        camera = Camera.objects.filter(id=camera_id).first()
        user = camera.user if camera else User.objects.first()

        # Handle uploaded image snapshot
        image_name = None
        if "image" in request.FILES:
            uploaded = request.FILES["image"]
            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
            image_name = f"alert_cam{camera_id}_{timestamp_str}.jpg"
            alerts_dir = Path(settings.MEDIA_ROOT)
            alerts_dir.mkdir(parents=True, exist_ok=True)
            save_path = alerts_dir / image_name
            with open(save_path, "wb+") as f:
                for chunk in uploaded.chunks():
                    f.write(chunk)

        alert = Alert.objects.create(
            user=user,
            camera=camera,
            alert_type=alert_type,
            severity=severity,
            message=message,
            confidence=confidence,
            image_name=image_name
        )
        return JsonResponse(alert.to_dict(), status=201)

    return JsonResponse({"error": "Method not allowed"}, status=405)


# ==============================================================================
# Live Video Stream Proxy (MJPEG)
# ==============================================================================

def stream_proxy(request, camera_id):
    """
    Proxies MJPEG stream from the Python AI microservice.
    Authenticates via Django session!
    """
    if not request.user.is_authenticated:
        return HttpResponse("Unauthorized", status=401)

    cam = get_object_or_404(Camera, id=camera_id, user=request.user)
    target_url = f"{AI_SERVICE_URL}/stream/{cam.id}?uid={request.user.id}&api_key={AI_API_KEY}"

    try:
        req = requests.get(target_url, stream=True, timeout=10)
        return StreamingHttpResponse(
            req.iter_content(chunk_size=1024),
            content_type=req.headers.get("content-type", "multipart/x-mixed-replace; boundary=frame")
        )
    except Exception as e:
        log.warning("Stream proxy connection failed for cam %s: %s", cam.id, e)
        # Return fallback placeholder image
        placeholder = b"HTTP/1.1 502 Bad Gateway\r\n\r\n"
        return HttpResponse("AI stream offline", status=502)


# ==============================================================================
# Face Enrolment & Model Adaptation Proxy
# ==============================================================================

@csrf_exempt
def faces_proxy(request):
    """List or enroll authorized faces for current user (synced with AuthorizedPerson ORM)."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    target_url = f"{AI_SERVICE_URL}/faces?uid={request.user.id}&api_key={AI_API_KEY}"

    if request.method == "GET":
        try:
            r = requests.get(target_url, headers=AI_HEADERS, timeout=5)
            people = r.json()
            if isinstance(people, list):
                for p in people:
                    pname = (p.get("name") or "").strip()
                    if pname:
                        AuthorizedPerson.objects.update_or_create(
                            user=request.user,
                            name=pname,
                            defaults={"sample_count": int(p.get("samples", 0)), "is_active": True},
                        )
            return JsonResponse(people, safe=False, status=r.status_code)
        except Exception:
            db_people = AuthorizedPerson.objects.filter(user=request.user, is_active=True)
            return JsonResponse([p.to_dict() for p in db_people], safe=False)

    if request.method == "POST":
        try:
            name = (request.POST.get("name") or "").strip()
            role = (request.POST.get("role") or "Resident").strip()
            files = [("images", (f.name, f.read(), f.content_type)) for f in request.FILES.getlist("images")]
            data = {"name": name}
            r = requests.post(target_url, data=data, files=files, headers=AI_HEADERS, timeout=15)
            payload = r.json()
            if r.ok and name:
                saved = int(payload.get("facesSaved", 0))
                person, created = AuthorizedPerson.objects.get_or_create(
                    user=request.user,
                    name=name,
                    defaults={"role": role, "sample_count": saved, "is_active": True},
                )
                if not created:
                    person.sample_count = person.sample_count + saved
                    person.role = role
                    person.is_active = True
                    person.save()
            return JsonResponse(payload, status=r.status_code)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def delete_face_proxy(request, name):
    """Delete an enrolled person from both AI service and Django AuthorizedPerson table."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    AuthorizedPerson.objects.filter(user=request.user, name=name).delete()
    target_url = f"{AI_SERVICE_URL}/faces/{name}?uid={request.user.id}&api_key={AI_API_KEY}"
    try:
        r = requests.delete(target_url, headers=AI_HEADERS, timeout=5)
        return JsonResponse(r.json(), status=r.status_code)
    except Exception:
        return JsonResponse({"deleted": True})


@csrf_exempt
def adapt_face_proxy(request):
    """Paper Fig 12: Model adaptation from snapshot."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    name = request.POST.get("name", "").strip()
    image_name = request.POST.get("image_name")
    img_file = request.FILES.get("image")

    img_bytes = None
    if img_file:
        img_bytes = img_file.read()
    elif image_name:
        img_path = Path(settings.MEDIA_ROOT) / image_name
        if img_path.is_file():
            img_bytes = img_path.read_bytes()

    if not img_bytes:
        return JsonResponse({"error": "Snapshot image not found"}, status=400)

    target_url = f"{AI_SERVICE_URL}/adapt-face?uid={request.user.id}&api_key={AI_API_KEY}"
    try:
        files = {"image": ("snapshot.jpg", img_bytes, "image/jpeg")}
        data = {"name": name}
        r = requests.post(target_url, data=data, files=files, headers=AI_HEADERS, timeout=15)
        payload = r.json()
        if r.ok and name:
            person, created = AuthorizedPerson.objects.get_or_create(
                user=request.user,
                name=name,
                defaults={"role": "Authorized", "sample_count": 1, "is_active": True},
            )
            if not created:
                person.sample_count += 1
                person.is_active = True
                person.save()
        return JsonResponse(payload, status=r.status_code)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)


@csrf_exempt
def audio_test_proxy(request):
    """Test acoustic glass breaking / gunshot detection."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    # 1. Trigger simulation in AI service
    try:
        requests.post(f"{AI_SERVICE_URL}/audio/test-event?event=glass_breaking", headers=AI_HEADERS, timeout=5)
    except Exception:
        pass

    # 2. Also register an alert in Django for the user's first camera
    cam = Camera.objects.filter(user=request.user).first()
    alert = Alert.objects.create(
        user=request.user,
        camera=cam,
        alert_type="Glass Breaking Sound Detected",
        severity="critical",
        message=f"Acoustic breach detected on {cam.name if cam else 'Primary Sensor'}: High frequency glass shatter (128 Mel-bank, 85% confidence)",
        confidence=0.85
    )
    return JsonResponse({"status": "alert_saved", "alert": alert.to_dict()})


@csrf_exempt
def detection_settings_view(request):
    """GET or update user's DetectionSettings ORM model and sync with AI service."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    settings_obj, _ = DetectionSettings.objects.get_or_create(user=request.user)

    if request.method == "GET":
        return JsonResponse(settings_obj.to_dict())

    if request.method in ("POST", "PUT"):
        try:
            data = json.loads(request.body.decode("utf-8")) if request.body else request.POST
        except Exception:
            data = request.POST

        if "suspiciousThreshold" in data:
            settings_obj.suspicious_threshold = max(0.3, min(0.95, float(data["suspiciousThreshold"])))
        if "faceConfidenceThreshold" in data:
            settings_obj.face_confidence_threshold = max(30.0, min(120.0, float(data["faceConfidenceThreshold"])))
        if "enableBehaviorDetection" in data:
            settings_obj.enable_behavior_detection = bool(data["enableBehaviorDetection"])
        if "enableMaskDetection" in data:
            settings_obj.enable_mask_detection = bool(data["enableMaskDetection"])
        if "enableAudioDetection" in data:
            settings_obj.enable_audio_detection = bool(data["enableAudioDetection"])
        if "alertCooldownSeconds" in data:
            settings_obj.alert_cooldown_seconds = max(5, int(data["alertCooldownSeconds"]))
        if "emailAlertsEnabled" in data:
            settings_obj.email_alerts_enabled = bool(data["emailAlertsEnabled"])
        if "notificationEmail" in data:
            settings_obj.notification_email = str(data["notificationEmail"]).strip()
        settings_obj.save()

        # Sync live thresholds with AI microservice
        try:
            requests.post(
                f"{AI_SERVICE_URL}/settings",
                json=settings_obj.to_dict(),
                headers=AI_HEADERS,
                timeout=3,
            )
        except Exception:
            pass

        return JsonResponse({"status": "saved", "settings": settings_obj.to_dict()})

    return JsonResponse({"error": "Method not allowed"}, status=405)


def ai_models_view(request):
    """Return registered AI/ML model artifacts from Django ORM + live AI service health."""
    if not request.user.is_authenticated:
        return JsonResponse({"error": "Unauthorized"}, status=401)

    artifacts = [m.to_dict() for m in AIModelArtifact.objects.filter(is_active=True)]
    live_health = {"status": "offline"}
    try:
        r = requests.get(f"{AI_SERVICE_URL}/health", timeout=2)
        if r.ok:
            live_health = r.json()
    except Exception:
        pass

    return JsonResponse({"models": artifacts, "live": live_health})
