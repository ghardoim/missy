from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from PIL import Image

from appearances.models import Appearance
from cameras.models import Camera
from people.models import FaceReference, Person

from .services.encoding import FaceEncodingError, encoding_from_image_bytes
from .services.unknown_visitors import register_unknown_visitor


def valid_image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (10, 10), "white").save(output, format="JPEG")
    return output.getvalue()


class EncodingValidationTests(SimpleTestCase):
    @patch("recognition.services.encoding.face_recognition.face_locations", return_value=[])
    def test_rejects_image_without_face(self, locations):
        with self.assertRaisesMessage(FaceEncodingError, "Nenhum rosto"):
            encoding_from_image_bytes(valid_image_bytes())

    @patch("recognition.services.encoding.face_recognition.face_locations", return_value=[(0, 1, 1, 0), (1, 2, 2, 1)])
    def test_rejects_image_with_multiple_faces(self, locations):
        with self.assertRaisesMessage(FaceEncodingError, "exatamente um rosto"):
            encoding_from_image_bytes(valid_image_bytes())


class UnknownVisitorRegistrationTests(TestCase):
    @patch("recognition.services.unknown_visitors._face_crop", return_value=b"jpeg-content")
    def test_unknown_face_creates_editable_visitor_reference_and_appearance(self, face_crop):
        camera = Camera.objects.create(name="Entrada")
        with TemporaryDirectory() as media_root, override_settings(MEDIA_ROOT=media_root):
            result = register_unknown_visitor(
                camera=camera,
                detected_at=timezone.now(),
                frame_content=b"frame",
                location=(0, 10, 10, 0),
                encoding=[0.0] * 128,
            )
        self.assertTrue(result.created)
        self.assertEqual(result.person.person_type, Person.Type.VISITOR)
        self.assertEqual(result.person.name, f"Visitante-{result.person.pk}")
        self.assertFalse(result.person.facial_recognition_consent)
        self.assertTrue(FaceReference.objects.filter(person=result.person).exists())
        self.assertTrue(Appearance.objects.filter(person=result.person, camera=camera).exists())
