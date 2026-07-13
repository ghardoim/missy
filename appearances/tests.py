from datetime import timedelta

from django.test import TestCase
from django.utils import timezone

from cameras.models import Camera
from core.models import SystemSettings
from people.models import Person

from .models import Appearance
from .services import record_appearance


class AppearanceDeduplicationTests(TestCase):
    def test_reuses_appearance_inside_window(self):
        settings = SystemSettings.load()
        settings.appearance_deduplication_minutes = 10
        settings.save()
        person = Person.objects.create(name="Gabriel", person_type=Person.Type.MEMBER)
        camera = Camera.objects.create(name="Entrada")
        now = timezone.now()
        first, created_first = record_appearance(person=person, camera=camera, detected_at=now, face_distance=.4)
        second, created_second = record_appearance(person=person, camera=camera, detected_at=now + timedelta(minutes=5), face_distance=.3)
        self.assertTrue(created_first)
        self.assertFalse(created_second)
        self.assertEqual(first.pk, second.pk)
        self.assertEqual(Appearance.objects.count(), 1)
