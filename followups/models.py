from django.conf import settings
from django.db import models


class FollowUp(models.Model):
    class Status(models.TextChoices):
        PENDING = "PENDING", "Pendente"
        IN_PROGRESS = "IN_PROGRESS", "Em andamento"
        COMPLETED = "COMPLETED", "Concluído"
        CANCELLED = "CANCELLED", "Cancelado"

    person = models.ForeignKey("people.Person", verbose_name="pessoa", on_delete=models.CASCADE, related_name="followups")
    assigned_to = models.ForeignKey(settings.AUTH_USER_MODEL, verbose_name="responsável", on_delete=models.SET_NULL, blank=True, null=True, related_name="assigned_followups")
    reason = models.CharField("motivo", max_length=250)
    notes = models.TextField("observações", blank=True)
    status = models.CharField("status", max_length=20, choices=Status.choices, default=Status.PENDING)
    due_at = models.DateTimeField("prazo", blank=True, null=True)
    completed_at = models.DateTimeField("concluído em", blank=True, null=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        ordering = ["status", "due_at", "-created_at"]
        verbose_name = "acompanhamento"
        verbose_name_plural = "acompanhamentos"

    def __str__(self) -> str:
        return f"{self.person}: {self.reason}"
