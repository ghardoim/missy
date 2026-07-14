from django.core.exceptions import ValidationError
from django.db import models


class Event(models.Model):
    title = models.CharField("título", max_length=200)
    description = models.TextField("descrição", blank=True)
    location = models.CharField("local", max_length=200, blank=True)
    starts_at = models.DateTimeField("início")
    ends_at = models.DateTimeField("término", blank=True, null=True)
    is_active = models.BooleanField("ativo", default=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        ordering = ["starts_at", "title"]
        verbose_name = "evento"
        verbose_name_plural = "eventos"
        indexes = [
            models.Index(fields=["starts_at"], name="event_start_date"),
            models.Index(fields=["is_active", "starts_at"], name="event_active_start"),
        ]

    def clean(self) -> None:
        if self.starts_at and self.ends_at and self.ends_at < self.starts_at:
            raise ValidationError({"ends_at": "O término não pode ser anterior ao início."})

    def __str__(self) -> str:
        return self.title
