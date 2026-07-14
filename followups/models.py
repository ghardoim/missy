from django.core.exceptions import ValidationError
from django.db import models


class Discipleship(models.Model):
    class Status(models.TextChoices):
        PENDING = "PENDING", "Pendente"
        IN_PROGRESS = "IN_PROGRESS", "Em andamento"
        COMPLETED = "COMPLETED", "Concluído"
        CANCELLED = "CANCELLED", "Cancelado"

    person = models.ForeignKey(
        "people.Person",
        verbose_name="pessoa discipulada",
        on_delete=models.CASCADE,
        related_name="discipleships",
    )
    discipler = models.ForeignKey(
        "people.Person",
        verbose_name="discipulador",
        on_delete=models.PROTECT,
        related_name="assigned_discipleships",
        limit_choices_to={"person_type": "MEMBER", "is_active": True},
    )
    reason = models.CharField("motivo", max_length=250)
    notes = models.TextField("observações", blank=True)
    status = models.CharField("status", max_length=20, choices=Status.choices, default=Status.PENDING)
    due_at = models.DateTimeField("prazo", blank=True, null=True)
    completed_at = models.DateTimeField("concluído em", blank=True, null=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        ordering = ["status", "due_at", "-created_at"]
        verbose_name = "discipulado"
        verbose_name_plural = "discipulados"

    def clean(self) -> None:
        errors = {}
        if self.person_id and self.discipler_id == self.person_id:
            errors["discipler"] = "Uma pessoa não pode discipular a si mesma."
        if self.discipler_id:
            from people.models import Person

            if self.discipler.person_type != Person.Type.MEMBER:
                errors["discipler"] = "O discipulador deve ser um membro."
        if errors:
            raise ValidationError(errors)

    def save(self, *args, **kwargs) -> None:
        self.full_clean()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.person}: {self.reason}"
