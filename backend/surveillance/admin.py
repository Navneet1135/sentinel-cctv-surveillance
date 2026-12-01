from django.contrib import admin
from .models import Camera, Alert, AuthorizedPerson, DetectionSettings, AIModelArtifact

@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'user', 'stream_url', 'status', 'last_heartbeat')
    list_filter = ('status', 'user')
    search_fields = ('name', 'stream_url')

@admin.register(Alert)
class AlertAdmin(admin.ModelAdmin):
    list_display = ('id', 'alert_type', 'severity', 'camera', 'user', 'confidence', 'timestamp')
    list_filter = ('severity', 'alert_type', 'user')
    search_fields = ('message', 'alert_type')

@admin.register(AuthorizedPerson)
class AuthorizedPersonAdmin(admin.ModelAdmin):
    list_display = ('id', 'name', 'role', 'sample_count', 'user', 'is_active', 'updated_at')
    list_filter = ('role', 'is_active', 'user')
    search_fields = ('name',)

@admin.register(DetectionSettings)
class DetectionSettingsAdmin(admin.ModelAdmin):
    list_display = ('user', 'suspicious_threshold', 'face_confidence_threshold', 'enable_behavior_detection', 'enable_mask_detection', 'enable_audio_detection', 'updated_at')

@admin.register(AIModelArtifact)
class AIModelArtifactAdmin(admin.ModelAdmin):
    list_display = ('name', 'model_type', 'framework', 'accuracy', 'dataset_name', 'is_active', 'trained_at')
    list_filter = ('model_type', 'is_active', 'framework')
    search_fields = ('name', 'dataset_name', 'file_path')
