from dataclasses import dataclass

import cv2
import face_recognition
import numpy as np

from core.models import SystemSettings
from people.models import FaceReference, Person


@dataclass(frozen=True)
class RecognitionResult:
    location: tuple[int, int, int, int]
    person: Person | None
    face_distance: float | None
    encoding: list[float]

    @property
    def recognized(self) -> bool:
        return self.person is not None


class RecognitionEngine:
    def __init__(self, tolerance: float | None = None) -> None:
        self.tolerance = tolerance if tolerance is not None else SystemSettings.load().recognition_tolerance

    def _references(self) -> tuple[list[np.ndarray], list[Person]]:
        references = FaceReference.objects.filter(person__is_active=True).select_related("person")
        encodings: list[np.ndarray] = []
        people: list[Person] = []
        for reference in references:
            if isinstance(reference.encoding, list) and len(reference.encoding) == 128:
                encodings.append(np.asarray(reference.encoding, dtype=float))
                people.append(reference.person)
        return encodings, people

    def recognize_image_bytes(self, content: bytes) -> list[RecognitionResult]:
        buffer = np.frombuffer(content, dtype=np.uint8)
        bgr_image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise ValueError("Frame inválido ou formato de imagem não suportado.")
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return self.recognize_frame(rgb_image)

    def recognize_frame(self, rgb_frame: np.ndarray) -> list[RecognitionResult]:
        locations = face_recognition.face_locations(rgb_frame)
        detected_encodings = face_recognition.face_encodings(rgb_frame, locations)
        known_encodings, people = self._references()
        results: list[RecognitionResult] = []
        for location, encoding in zip(locations, detected_encodings):
            if not known_encodings:
                results.append(RecognitionResult(location=location, person=None, face_distance=None, encoding=encoding.astype(float).tolist()))
                continue
            distances = face_recognition.face_distance(known_encodings, encoding)
            best_index = int(np.argmin(distances))
            distance = float(distances[best_index])
            person = people[best_index] if distance <= self.tolerance else None
            results.append(RecognitionResult(location=location, person=person, face_distance=distance, encoding=encoding.astype(float).tolist()))
        return results
