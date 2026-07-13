from dataclasses import dataclass

import cv2
import face_recognition
import numpy as np
from django.core.files.base import ContentFile
from django.db import transaction

from appearances.services import record_appearance
from core.models import SystemSettings
from people.models import FaceReference, Person


@dataclass(frozen=True)
class UnknownVisitorResult:
    person: Person
    face_distance: float | None
    created: bool


def _face_crop(frame_content: bytes, location: tuple[int, int, int, int]) -> bytes:
    frame = cv2.imdecode(np.frombuffer(frame_content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Não foi possível recortar o rosto do frame.")
    top, right, bottom, left = location
    height, width = frame.shape[:2]
    margin_y = max(12, (bottom - top) // 4)
    margin_x = max(12, (right - left) // 4)
    crop = frame[max(0, top - margin_y):min(height, bottom + margin_y), max(0, left - margin_x):min(width, right + margin_x)]
    success, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Não foi possível codificar o recorte facial.")
    return encoded.tobytes()


@transaction.atomic
def register_unknown_visitor(*, camera, detected_at, frame_content: bytes, location, encoding: list[float]) -> UnknownVisitorResult:
    settings = SystemSettings.objects.select_for_update().get(pk=SystemSettings.load().pk)
    references = list(FaceReference.objects.filter(person__is_active=True).select_related("person"))
    if references:
        known = [np.asarray(reference.encoding, dtype=float) for reference in references]
        distances = face_recognition.face_distance(known, np.asarray(encoding, dtype=float))
        best_index = int(np.argmin(distances))
        distance = float(distances[best_index])
        if distance <= settings.recognition_tolerance:
            person = references[best_index].person
            record_appearance(person=person, camera=camera, detected_at=detected_at, face_distance=distance)
            return UnknownVisitorResult(person=person, face_distance=distance, created=False)

    person = Person.objects.create(
        name="Visitante",
        person_type=Person.Type.VISITOR,
        facial_recognition_consent=False,
    )
    person.name = f"Visitante-{person.pk}"
    person.save(update_fields=["name", "updated_at"])
    image = ContentFile(_face_crop(frame_content, tuple(location)), name=f"visitante-{person.pk}.jpg")
    reference = FaceReference(
        person=person,
        image=image,
        encoding=encoding,
    )
    reference.full_clean()
    reference.save()
    record_appearance(person=person, camera=camera, detected_at=detected_at, face_distance=None)
    return UnknownVisitorResult(person=person, face_distance=None, created=True)
