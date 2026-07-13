from datetime import timedelta

from django.db import transaction

from core.models import SystemSettings
from people.models import Person

from .models import Appearance


@transaction.atomic
def record_appearance(*, person: Person, camera, detected_at, face_distance: float | None) -> tuple[Appearance, bool]:
    settings = SystemSettings.load()
    Person.objects.select_for_update().get(pk=person.pk)
    window_start = detected_at - timedelta(minutes=settings.appearance_deduplication_minutes)
    existing = Appearance.objects.filter(
        person=person,
        camera=camera,
        detected_at__gte=window_start,
        detected_at__lte=detected_at,
    ).order_by("-detected_at").first()
    if existing:
        return existing, False
    return Appearance.objects.create(
        person=person,
        camera=camera,
        detected_at=detected_at,
        face_distance=face_distance,
    ), True
