from django.db import models
from django.utils import timezone


class Recommendation(models.Model):
    class Kind(models.TextChoices):
        REPEATED_REFERENCE = "REPEATED_REFERENCE", "Revisar referência"
        LOW_COMPETENCY = "LOW_COMPETENCY", "Reforçar competência"
        CASE_REVIEW = "CASE_REVIEW", "Revisão do Caso"

    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativa"
        RESOLVED = "RESOLVED", "Resolvida"

    student = models.ForeignKey("classrooms.StudentProfile", on_delete=models.CASCADE, related_name="recommendations")
    progress = models.ForeignKey("learning.StudentCaseProgress", on_delete=models.CASCADE, related_name="recommendations")
    kind = models.CharField(max_length=30, choices=Kind.choices)
    key = models.CharField(max_length=160)
    title = models.CharField(max_length=200)
    message = models.TextField()
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    occurrences = models.PositiveIntegerField(default=1)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    resolved_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["student", "progress", "kind", "key"], name="unique_orion_recommendation")]

    def resolve(self):
        self.status = self.Status.RESOLVED
        self.resolved_at = timezone.now()
        self.save(update_fields=["status", "resolved_at", "updated_at"])

