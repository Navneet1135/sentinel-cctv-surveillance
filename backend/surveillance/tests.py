from django.contrib.auth.models import User
from django.test import Client, TestCase

from surveillance.models import AIModelArtifact, Alert, AuthorizedPerson, Camera, DetectionSettings


class SurveillanceModelsAndAPITests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="tester", email="tester@cctv.local", password="secret")
        self.client = Client()
        self.client.force_login(self.user)

    def test_orm_models_creation(self):
        cam = Camera.objects.create(user=self.user, name="Gate Cam", stream_url="sample:demo.mp4")
        alert = Alert.objects.create(
            user=self.user,
            camera=cam,
            alert_type="Intruder Detected",
            severity="critical",
            message="Suspicious behavior",
            confidence=0.92,
        )
        person = AuthorizedPerson.objects.create(user=self.user, name="Navneet", role="Owner", sample_count=4)
        settings_obj = DetectionSettings.objects.create(user=self.user, suspicious_threshold=0.75)
        artifact = AIModelArtifact.objects.create(
            name="Test LRCN",
            model_type="behavior",
            framework="TensorFlow / Keras",
            file_path="python/models/lrcn.keras",
            dataset_name="AIRTLab",
            accuracy=1.0,
        )

        self.assertEqual(cam.to_dict()["name"], "Gate Cam")
        self.assertEqual(alert.to_dict()["cameraName"], "Gate Cam")
        self.assertEqual(person.to_dict()["samples"], 4)
        self.assertAlmostEqual(settings_obj.to_dict()["suspiciousThreshold"], 0.75)
        self.assertEqual(artifact.to_dict()["modelType"], "behavior")

    def test_settings_and_models_endpoints(self):
        AIModelArtifact.objects.create(
            name="LRCN Behavior Classifier",
            model_type="behavior",
            framework="TensorFlow / Keras",
            file_path="python/models/lrcn.keras",
            dataset_name="AIRTLab",
            accuracy=1.0,
        )

        res = self.client.get("/api/settings")
        self.assertEqual(res.status_code, 200)
        self.assertAlmostEqual(res.json()["suspiciousThreshold"], 0.70)

        res_post = self.client.post(
            "/api/settings",
            data='{"suspiciousThreshold": 0.85, "enableMaskDetection": false}',
            content_type="application/json",
        )
        self.assertEqual(res_post.status_code, 200)
        self.assertAlmostEqual(res_post.json()["settings"]["suspiciousThreshold"], 0.85)
        self.assertFalse(res_post.json()["settings"]["enableMaskDetection"])

        res_models = self.client.get("/api/models")
        self.assertEqual(res_models.status_code, 200)
        self.assertEqual(len(res_models.json()["models"]), 1)
