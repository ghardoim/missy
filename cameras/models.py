import secrets
import uuid

from django.db import models


def generate_access_token() -> str:
    return secrets.token_urlsafe(48)


class Camera(models.Model):
    name = models.CharField("nome", max_length=150)
    identifier = models.UUIDField("identificador", default=uuid.uuid4, unique=True, editable=False)
    access_token = models.CharField("token de acesso", max_length=128, default=generate_access_token, editable=False)
    is_active = models.BooleanField("ativa", default=True)
    capture_interval_ms = models.PositiveIntegerField("intervalo de captura (ms)", default=1000)
    last_frame_received_at = models.DateTimeField("último frame recebido em", blank=True, null=True)
    created_at = models.DateTimeField("criada em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizada em", auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "câmera"
        verbose_name_plural = "câmeras"

    def rotate_token(self) -> None:
        self.access_token = generate_access_token()
        self.save(update_fields=["access_token", "updated_at"])

    def token_matches(self, candidate: str) -> bool:
        return bool(candidate) and secrets.compare_digest(self.access_token, candidate)

    def __str__(self) -> str:
        return self.name
