import secrets

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models


def generate_access_code():
    return secrets.token_urlsafe(6).upper().replace("-", "A").replace("_", "B")


class StudentProfile(models.Model):
    person = models.OneToOneField("people.Person", on_delete=models.CASCADE, related_name="student_profile")
    access_identifier = models.SlugField(max_length=80, unique=True)
    simplified_access_enabled = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        permissions = [("manage_student_access", "Pode gerenciar acesso simplificado de aluno")]

    def __str__(self):
        return self.person.name


class GuardianStudentRelationship(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativo"
        INACTIVE = "INACTIVE", "Inativo"

    guardian = models.ForeignKey("people.Person", on_delete=models.CASCADE, related_name="guardian_relationships")
    student = models.ForeignKey("people.Person", on_delete=models.CASCADE, related_name="student_guardian_relationships")
    relationship_type = models.CharField(max_length=80, blank=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["guardian", "student"], name="unique_guardian_student")]

    def clean(self):
        if self.guardian_id == self.student_id:
            raise ValidationError("Responsável e aluno devem ser pessoas diferentes.")
        if self.student_id and not StudentProfile.objects.filter(person_id=self.student_id).exists():
            raise ValidationError({"student": "A pessoa selecionada não possui perfil de aluno."})

    def save(self, *args, **kwargs):
        self.full_clean()
        return super().save(*args, **kwargs)


class Classroom(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativa"
        ARCHIVED = "ARCHIVED", "Arquivada"

    name = models.CharField(max_length=150)
    description = models.TextField(blank=True)
    leaders = models.ManyToManyField(settings.AUTH_USER_MODEL, related_name="acv_classrooms", blank=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    access_code = models.CharField(max_length=16, unique=True, default=generate_access_code)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        permissions = [("view_classroom_progress", "Pode acompanhar progresso da turma")]

    def __str__(self):
        return self.name


class Enrollment(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativa"
        INACTIVE = "INACTIVE", "Inativa"

    classroom = models.ForeignKey(Classroom, on_delete=models.PROTECT, related_name="enrollments")
    student = models.ForeignKey(StudentProfile, on_delete=models.PROTECT, related_name="enrollments")
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    enrolled_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["classroom", "student"], name="unique_classroom_student")]

