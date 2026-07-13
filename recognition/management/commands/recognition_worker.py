import logging
import time
from datetime import datetime

from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from appearances.services import record_appearance
from cameras.models import Camera
from recognition.services.engine import RecognitionEngine
from recognition.services.frame_storage import FrameStorage
from recognition.services.unknown_visitors import register_unknown_visitor

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Processa o frame mais recente de cada câmera ativa."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--once", action="store_true", help="Executa somente uma varredura (útil para diagnóstico).")

    def handle(self, *args, **options) -> None:
        storage = FrameStorage()
        self.stdout.write(self.style.SUCCESS("Recognition worker iniciado."))
        while True:
            try:
                cameras = list(Camera.objects.filter(is_active=True))
            except Exception:
                logger.exception("Banco ainda indisponível para o recognition worker")
                cameras = []
            for camera in cameras:
                try:
                    stored = storage.take_latest(camera.identifier)
                    if stored is None:
                        continue
                    received_at = datetime.fromisoformat(stored.metadata["received_at"])
                    if timezone.is_naive(received_at):
                        received_at = timezone.make_aware(received_at)
                    age = (timezone.now() - received_at).total_seconds()
                    if age > settings.FRAME_MAX_AGE_SECONDS:
                        logger.info("Frame expirado ignorado para câmera %s", camera.identifier)
                        continue
                    results = RecognitionEngine().recognize_image_bytes(stored.content)
                    displayed_faces = []
                    for result in results:
                        person = result.person
                        recognized = result.recognized
                        if person is None:
                            try:
                                visitor = register_unknown_visitor(
                                    camera=camera,
                                    detected_at=received_at,
                                    frame_content=stored.content,
                                    location=result.location,
                                    encoding=result.encoding,
                                )
                                person = visitor.person
                                recognized = True
                                if visitor.created:
                                    logger.info("Visitante criado: person_id=%s camera_id=%s", person.pk, camera.pk)
                            except Exception:
                                logger.exception("Não foi possível cadastrar rosto desconhecido na camera_id=%s", camera.pk)
                        else:
                            _, created = record_appearance(
                                person=person,
                                camera=camera,
                                detected_at=received_at,
                                face_distance=result.face_distance,
                            )
                            if created:
                                logger.info("Aparição registrada: person_id=%s camera_id=%s", person.pk, camera.pk)
                        displayed_faces.append({
                            "location": list(result.location),
                            "label": person.name if person else "Visitante",
                            "recognized": recognized,
                        })
                    storage.store_recognition_result(camera.identifier, {
                        "frame_id": stored.metadata.get("frame_id"),
                        "processed_at": timezone.now().isoformat(),
                        "width": stored.metadata.get("width"),
                        "height": stored.metadata.get("height"),
                        "faces": displayed_faces,
                    })
                except Exception:
                    logger.exception("Erro recuperável processando camera_id=%s", camera.pk)
            if options["once"]:
                break
            time.sleep(settings.RECOGNITION_WORKER_SLEEP_SECONDS)
