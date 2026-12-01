"""URL routing for surveillance app."""
from django.urls import path
from . import views

urlpatterns = [
    # Pages
    path('', views.dashboard_view, name='dashboard'),
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),

    # Authentication API
    path('api/auth/login', views.api_login, name='api_login'),
    path('api/auth/register', views.api_register, name='api_register'),
    path('api/auth/logout', views.api_logout, name='api_logout'),

    # Camera Management API
    path('api/cameras', views.camera_list_create, name='camera_list_create'),
    path('api/cameras/', views.camera_list_create, name='camera_list_create_slash'),
    path('api/cameras/<int:camera_id>', views.camera_delete, name='camera_delete'),
    path('api/cameras/<int:camera_id>/', views.camera_delete, name='camera_delete_slash'),
    path('api/cameras/heartbeat', views.camera_heartbeat, name='camera_heartbeat'),
    path('api/cameras/internal', views.cameras_internal, name='cameras_internal'),

    # Alerts API
    path('api/alerts', views.alert_list_create, name='alert_list_create'),
    path('api/alerts/', views.alert_list_create, name='alert_list_create_slash'),

    # Live Video Stream
    path('stream/<int:camera_id>', views.stream_proxy, name='stream_proxy'),
    path('stream/<int:camera_id>/', views.stream_proxy, name='stream_proxy_slash'),

    # Face Enrolment & Model Adaptation API (Paper Fig 12)
    path('api/faces', views.faces_proxy, name='faces_proxy'),
    path('api/faces/', views.faces_proxy, name='faces_proxy_slash'),
    path('api/faces/<str:name>', views.delete_face_proxy, name='delete_face_proxy'),
    path('api/faces/<str:name>/', views.delete_face_proxy, name='delete_face_proxy_slash'),
    path('api/adapt-face', views.adapt_face_proxy, name='adapt_face_proxy'),

    # Sound Detector Test
    path('api/audio/test-event', views.audio_test_proxy, name='audio_test_proxy'),

    # Detection Settings & AI Model Registry API
    path('api/settings', views.detection_settings_view, name='detection_settings'),
    path('api/settings/', views.detection_settings_view, name='detection_settings_slash'),
    path('api/models', views.ai_models_view, name='ai_models'),
    path('api/models/', views.ai_models_view, name='ai_models_slash'),
]
