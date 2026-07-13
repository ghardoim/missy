from django.core.exceptions import ValidationError
from django.test import TestCase

from .models import SystemSettings


class SystemSettingsTests(TestCase):
    def test_load_returns_singleton(self):
        first = SystemSettings.load()
        second = SystemSettings.load()
        self.assertEqual(first.pk, 1)
        self.assertEqual(first.pk, second.pk)
        self.assertEqual(SystemSettings.objects.count(), 1)

    def test_cannot_delete_singleton(self):
        with self.assertRaises(ValidationError):
            SystemSettings.load().delete()
