import fakeredis
from io import BytesIO
from unittest.mock import patch

from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from recognition.services.frame_storage import FrameStorage

from .models import Camera


class CameraTokenTests(TestCase):
    def test_token_matches_only_exact_token(self):
        camera = Camera.objects.create(name="Entrada")
        self.assertTrue(camera.token_matches(camera.access_token))
        self.assertFalse(camera.token_matches("invalid"))
        self.assertFalse(camera.token_matches(""))

    @patch("cameras.views.FrameStorage.store_latest")
    def test_frame_endpoint_rejects_wrong_token_and_accepts_camera_token(self, store_latest):
        camera = Camera.objects.create(name="Entrada")
        output = BytesIO()
        Image.new("RGB", (20, 20), "white").save(output, format="JPEG")
        url = reverse("camera_frame_upload", args=[camera.identifier])
        denied = self.client.post(url, output.getvalue(), content_type="image/jpeg", HTTP_X_CAMERA_TOKEN="wrong")
        self.assertEqual(denied.status_code, 403)
        accepted = self.client.post(url, output.getvalue(), content_type="image/jpeg", HTTP_X_CAMERA_TOKEN=camera.access_token)
        self.assertEqual(accepted.status_code, 202)
        self.assertTrue(accepted.json()["accepted"])
        self.assertIn("frame_id", accepted.json())
        store_latest.assert_called_once()

    @patch("cameras.views.FrameStorage.get_recognition_result")
    def test_recognition_result_requires_camera_token(self, get_result):
        camera = Camera.objects.create(name="Entrada")
        get_result.return_value = {"frame_id": "1", "faces": [{"label": "Gabriel"}]}
        url = reverse("camera_frame_upload", args=[camera.identifier])
        denied = self.client.get(url, HTTP_X_CAMERA_TOKEN="wrong")
        self.assertEqual(denied.status_code, 403)
        accepted = self.client.get(url, HTTP_X_CAMERA_TOKEN=camera.access_token)
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.json()["faces"][0]["label"], "Gabriel")


class FrameStorageTests(TestCase):
    @override_settings(FRAME_TTL_SECONDS=60)
    def test_new_frame_overwrites_previous(self):
        storage = FrameStorage(client=fakeredis.FakeRedis())
        storage.store_latest("abc", b"first", {"frame_id": "1"})
        storage.store_latest("abc", b"second", {"frame_id": "2"})
        frame_key, metadata_key = storage.keys("abc")
        self.assertEqual(storage.client.get(frame_key), b"second")
        self.assertIn(b'"frame_id": "2"', storage.client.get(metadata_key))

    @override_settings(FRAME_TTL_SECONDS=60)
    def test_recognition_result_overwrites_previous(self):
        storage = FrameStorage(client=fakeredis.FakeRedis())
        storage.store_recognition_result("abc", {"frame_id": "1", "faces": []})
        storage.store_recognition_result("abc", {"frame_id": "2", "faces": [{"label": "Visitante"}]})
        result = storage.get_recognition_result("abc")
        self.assertEqual(result["frame_id"], "2")
        self.assertEqual(result["faces"][0]["label"], "Visitante")
