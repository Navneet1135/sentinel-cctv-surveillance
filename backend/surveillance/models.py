"""Database models for Sentinel CCTV Surveillance."""
from django.db import models
from django.contrib.auth.models import User


class Camera(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='cameras')
    name = models.CharField(max_length=150)
    stream_url = models.CharField(max_length=500)
    status = models.CharField(max_length=30, default='ONLINE')
    last_heartbeat = models.DateTimeField(auto_now=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['id']

    def __str__(self):
        return f"{self.name} (User: {self.user.username})"

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'streamUrl': self.stream_url,
            'stream_url': self.stream_url,
            'status': self.status,
            'userId': self.user.id,
            'ownerId': self.user.id,
            'lastHeartbeat': self.last_heartbeat.isoformat() if self.last_heartbeat else None
        }


class Alert(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='alerts')
    camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True, blank=True, related_name='alerts')
    alert_type = models.CharField(max_length=100)
    severity = models.CharField(max_length=30, default='warning')
    message = models.TextField()
    confidence = models.FloatField(default=0.0)
    image_name = models.CharField(max_length=255, null=True, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        return f"[{self.severity.upper()}] {self.alert_type} on {self.camera.name if self.camera else 'N/A'}"

    def to_dict(self):
        return {
            'id': self.id,
            'cameraId': self.camera.id if self.camera else None,
            'cameraName': self.camera.name if self.camera else 'Unknown Camera',
            'alertType': self.alert_type,
            'alert_type': self.alert_type,
            'severity': self.severity,
            'message': self.message,
            'confidence': self.confidence,
            'imageName': self.image_name,
            'image_name': self.image_name,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }


class AuthorizedPerson(models.Model):
    """Stores enrolled authorized personnel synced with the LBPH face recognizer."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='authorized_people')
    name = models.CharField(max_length=80)
    role = models.CharField(max_length=60, default='Resident')
    sample_count = models.PositiveIntegerField(default=0)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('user', 'name')
        ordering = ['name']

    def __str__(self):
        return f"{self.name} ({self.sample_count} samples - {self.user.username})"

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'role': self.role,
            'samples': self.sample_count,
            'sampleCount': self.sample_count,
            'isActive': self.is_active,
            'createdAt': self.created_at.isoformat() if self.created_at else None,
            'updatedAt': self.updated_at.isoformat() if self.updated_at else None,
        }


class DetectionSettings(models.Model):
    """Per-user surveillance detection thresholds and AI module toggles."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='detection_settings')
    suspicious_threshold = models.FloatField(default=0.70)
    face_confidence_threshold = models.FloatField(default=70.0)
    enable_behavior_detection = models.BooleanField(default=True)
    enable_mask_detection = models.BooleanField(default=True)
    enable_audio_detection = models.BooleanField(default=True)
    alert_cooldown_seconds = models.PositiveIntegerField(default=60)
    email_alerts_enabled = models.BooleanField(default=False)
    notification_email = models.EmailField(blank=True, default='')
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name_plural = 'Detection settings'

    def __str__(self):
        return f"Settings ({self.user.username} | thr={self.suspicious_threshold:.2f})"

    def to_dict(self):
        return {
            'suspiciousThreshold': self.suspicious_threshold,
            'faceConfidenceThreshold': self.face_confidence_threshold,
            'enableBehaviorDetection': self.enable_behavior_detection,
            'enableMaskDetection': self.enable_mask_detection,
            'enableAudioDetection': self.enable_audio_detection,
            'alertCooldownSeconds': self.alert_cooldown_seconds,
            'emailAlertsEnabled': self.email_alerts_enabled,
            'notificationEmail': self.notification_email,
            'updatedAt': self.updated_at.isoformat() if self.updated_at else None,
        }


class AIModelArtifact(models.Model):
    """Registry of trained AI/ML model artifacts powering the surveillance pipeline."""
    MODEL_TYPES = [
        ('behavior', 'Behavior Analysis (LRCN)'),
        ('mask', 'Face Mask Compliance'),
        ('audio', 'Acoustic Event Classifier'),
        ('face', 'Face Recognition (LBPH)'),
    ]

    name = models.CharField(max_length=120, unique=True)
    model_type = models.CharField(max_length=30, choices=MODEL_TYPES)
    framework = models.CharField(max_length=80, default='TensorFlow / Keras')
    file_path = models.CharField(max_length=255)
    dataset_name = models.CharField(max_length=160)
    accuracy = models.FloatField(default=0.0)
    is_active = models.BooleanField(default=True)
    notes = models.TextField(blank=True, default='')
    trained_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['model_type', 'name']

    def __str__(self):
        return f"{self.name} ({self.accuracy * 100:.1f}%)"

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'modelType': self.model_type,
            'framework': self.framework,
            'filePath': self.file_path,
            'datasetName': self.dataset_name,
            'accuracy': self.accuracy,
            'isActive': self.is_active,
            'notes': self.notes,
            'trainedAt': self.trained_at.isoformat() if self.trained_at else None,
        }
