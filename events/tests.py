from datetime import datetime

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import Event


class EventValidationTests(TestCase):
    def test_end_cannot_be_before_start(self):
        event = Event(
            title="Culto especial",
            starts_at=timezone.make_aware(datetime(2026, 7, 20, 19, 0)),
            ends_at=timezone.make_aware(datetime(2026, 7, 20, 18, 0)),
        )

        with self.assertRaises(ValidationError):
            event.full_clean()


class DashboardCalendarTests(TestCase):
    def test_selected_month_displays_event(self):
        user = get_user_model().objects.create_superuser(
            username="admin-eventos",
            password="test-password",
        )
        event = Event.objects.create(
            title="Conferência",
            starts_at=timezone.make_aware(datetime(2026, 7, 20, 19, 30)),
        )
        self.client.force_login(user)

        response = self.client.get(reverse("dashboard"), {"month": "2026-07"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Julho de 2026")
        self.assertContains(response, event.title)
        self.assertContains(response, "19:30")
