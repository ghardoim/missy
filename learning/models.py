from pathlib import Path

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import FileExtensionValidator
from django.db import models
from django.utils import timezone


class Asset(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativo"
        ARCHIVED = "ARCHIVED", "Arquivado"

    file = models.FileField(upload_to="acv/assets/%Y/%m/", validators=[FileExtensionValidator(["jpg", "jpeg", "png", "webp", "mp3", "wav", "mp4", "webm", "pdf"])] )
    original_filename = models.CharField(max_length=255)
    mime_type = models.CharField(max_length=120)
    size = models.PositiveBigIntegerField()
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="acv_assets")
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    created_at = models.DateTimeField(auto_now_add=True)

    def clean(self):
        allowed = {"image/jpeg", "image/png", "image/webp", "audio/mpeg", "audio/wav", "video/mp4", "video/webm", "application/pdf"}
        if self.mime_type not in allowed:
            raise ValidationError({"file": "Tipo de arquivo não permitido."})
        if self.size > getattr(settings, "ACV_MAX_ASSET_BYTES", 25 * 1024 * 1024):
            raise ValidationError({"file": "Arquivo excede o limite permitido."})
        self.original_filename = Path(self.original_filename).name[:255]

    def delete(self, *args, **kwargs):
        if self.activities.exists() or self.case_covers.exists():
            raise ValidationError("O asset está em uso e não pode ser excluído.")
        return super().delete(*args, **kwargs)


class LearningCase(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativo"
        ARCHIVED = "ARCHIVED", "Arquivado"

    code = models.CharField(max_length=50, unique=True)
    title = models.CharField(max_length=200)
    summary = models.CharField(max_length=300, blank=True)
    description = models.TextField(blank=True)
    cover_asset = models.ForeignKey(Asset, on_delete=models.PROTECT, related_name="case_covers", blank=True, null=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="created_learning_cases")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["title"]
        permissions = [("publish_caseversion", "Pode publicar versões de Casos"), ("duplicate_learningcase", "Pode duplicar Casos")]

    def __str__(self):
        return f"{self.code} — {self.title}"


class CaseVersion(models.Model):
    class Status(models.TextChoices):
        DRAFT = "DRAFT", "Rascunho"
        PUBLISHED = "PUBLISHED", "Publicada"
        ARCHIVED = "ARCHIVED", "Arquivada"

    learning_case = models.ForeignKey(LearningCase, on_delete=models.PROTECT, related_name="versions")
    version_number = models.PositiveIntegerField()
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.DRAFT)
    completion_config = models.JSONField(default=dict, blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="created_case_versions")
    published_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="published_case_versions", blank=True, null=True)
    published_at = models.DateTimeField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["learning_case", "version_number"], name="unique_case_version")]
        ordering = ["-version_number"]

    @property
    def is_editable(self):
        return self.status == self.Status.DRAFT

    def save(self, *args, **kwargs):
        if self.pk:
            previous = CaseVersion.objects.get(pk=self.pk)
            if previous.status == self.Status.PUBLISHED and self.status == self.Status.PUBLISHED:
                editable = {"published_at", "published_by_id", "status"}
                changed = any(getattr(previous, f) != getattr(self, f) for f in ["learning_case_id", "version_number", "completion_config"])
                if changed:
                    raise ValidationError("Versões publicadas são imutáveis.")
        return super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.learning_case} v{self.version_number}"


class CaseStage(models.Model):
    case_version = models.ForeignKey(CaseVersion, on_delete=models.CASCADE, related_name="stages")
    title = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    display_order = models.PositiveIntegerField(default=1)
    is_required = models.BooleanField(default=True)
    unlock_configuration = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["display_order", "pk"]
        constraints = [models.UniqueConstraint(fields=["case_version", "display_order"], name="unique_stage_order")]

    def clean(self):
        if self.case_version_id and CaseVersion.objects.filter(pk=self.case_version_id).exclude(status=CaseVersion.Status.DRAFT).exists():
            raise ValidationError("Somente versões em rascunho podem ser alteradas.")

    def save(self, *args, **kwargs):
        self.full_clean()
        return super().save(*args, **kwargs)


class CompetencyTag(models.Model):
    code = models.SlugField(max_length=60, unique=True)
    name = models.CharField(max_length=120)

    def __str__(self):
        return self.name


class ScriptureReference(models.Model):
    reference = models.CharField(max_length=120, unique=True)

    def __str__(self):
        return self.reference


class Activity(models.Model):
    class Type(models.TextChoices):
        TEXT_CONTENT = "TEXT_CONTENT", "Conteúdo de texto"
        BRIEFING = "BRIEFING", "Briefing"
        IMAGE = "IMAGE", "Imagem"
        AUDIO = "AUDIO", "Áudio"
        VIDEO = "VIDEO", "Vídeo"
        DOCUMENT = "DOCUMENT", "Documento"
        CLUE = "CLUE", "Pista"
        SINGLE_CHOICE = "SINGLE_CHOICE", "Escolha única"
        MULTIPLE_CHOICE = "MULTIPLE_CHOICE", "Múltipla escolha"
        TEXT_INPUT = "TEXT_INPUT", "Resposta de texto"
        CIPHER_CHALLENGE = "CIPHER_CHALLENGE", "Desafio de cifra"
        MEMORY_VERSE = "MEMORY_VERSE", "Memorização"
        FAMILY_MISSION = "FAMILY_MISSION", "Missão familiar"
        FINAL_REPORT = "FINAL_REPORT", "Relatório final"

    stage = models.ForeignKey(CaseStage, on_delete=models.CASCADE, related_name="activities")
    activity_type = models.CharField(max_length=30, choices=Type.choices)
    title = models.CharField(max_length=200)
    instructions = models.TextField(blank=True)
    display_order = models.PositiveIntegerField(default=1)
    is_required = models.BooleanField(default=True)
    public_config = models.JSONField(default=dict, blank=True)
    evaluation_config = models.JSONField(default=dict, blank=True)
    completion_config = models.JSONField(default=dict, blank=True)
    attempt_limit = models.PositiveIntegerField(blank=True, null=True)
    asset = models.ForeignKey(Asset, on_delete=models.PROTECT, related_name="activities", blank=True, null=True)
    competency_tags = models.ManyToManyField(CompetencyTag, blank=True, related_name="activities")
    scripture_references = models.ManyToManyField(ScriptureReference, blank=True, related_name="activities")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["display_order", "pk"]
        constraints = [models.UniqueConstraint(fields=["stage", "display_order"], name="unique_activity_order")]

    def clean(self):
        if self.stage_id and CaseVersion.objects.filter(pk=self.stage.case_version_id).exclude(status=CaseVersion.Status.DRAFT).exists():
            raise ValidationError("Somente versões em rascunho podem ser alteradas.")
        from .registry import activity_registry
        activity_registry.get(self.activity_type).validate(self.public_config, self.evaluation_config)

    def save(self, *args, **kwargs):
        self.full_clean()
        return super().save(*args, **kwargs)


class CaseRelease(models.Model):
    class Status(models.TextChoices):
        ACTIVE = "ACTIVE", "Ativa"
        CANCELLED = "CANCELLED", "Cancelada"

    case_version = models.ForeignKey(CaseVersion, on_delete=models.PROTECT, related_name="releases")
    classroom = models.ForeignKey("classrooms.Classroom", on_delete=models.PROTECT, related_name="case_releases")
    released_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="released_cases")
    released_at = models.DateTimeField(auto_now_add=True)
    available_from = models.DateTimeField(default=timezone.now)
    available_until = models.DateTimeField(blank=True, null=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ACTIVE)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["case_version", "classroom"], name="unique_case_classroom_release")]
        permissions = [("release_caseversion", "Pode liberar Caso para turma")]

    def clean(self):
        if self.case_version_id and self.case_version.status != CaseVersion.Status.PUBLISHED:
            raise ValidationError({"case_version": "Somente versões publicadas podem ser liberadas."})
        if self.available_until and self.available_until <= self.available_from:
            raise ValidationError({"available_until": "O término deve ser posterior ao início."})

    def is_available(self, at=None):
        at = at or timezone.now()
        return self.status == self.Status.ACTIVE and self.available_from <= at and (not self.available_until or at <= self.available_until)


class StudentCaseProgress(models.Model):
    class Status(models.TextChoices):
        NOT_STARTED = "NOT_STARTED", "Não iniciado"
        IN_PROGRESS = "IN_PROGRESS", "Em andamento"
        COMPLETED = "COMPLETED", "Concluído"
        BLOCKED = "BLOCKED", "Bloqueado"
        EXPIRED = "EXPIRED", "Expirado"

    release = models.ForeignKey(CaseRelease, on_delete=models.PROTECT, related_name="student_progresses")
    student = models.ForeignKey("classrooms.StudentProfile", on_delete=models.PROTECT, related_name="case_progresses")
    status = models.CharField(max_length=15, choices=Status.choices, default=Status.NOT_STARTED)
    current_stage = models.ForeignKey(CaseStage, on_delete=models.SET_NULL, blank=True, null=True)
    score = models.FloatField(default=0)
    percentage = models.FloatField(default=0)
    started_at = models.DateTimeField(blank=True, null=True)
    completed_at = models.DateTimeField(blank=True, null=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["release", "student"], name="unique_release_student_progress")]


class ActivityProgress(models.Model):
    progress = models.ForeignKey(StudentCaseProgress, on_delete=models.CASCADE, related_name="activity_progresses")
    activity = models.ForeignKey(Activity, on_delete=models.PROTECT, related_name="student_progresses")
    completed = models.BooleanField(default=False)
    best_score = models.FloatField(default=0)
    attempts_count = models.PositiveIntegerField(default=0)
    completed_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["progress", "activity"], name="unique_progress_activity")]


class ActivityAttempt(models.Model):
    activity_progress = models.ForeignKey(ActivityProgress, on_delete=models.CASCADE, related_name="attempts")
    submitted_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="activity_attempts")
    response = models.JSONField(default=dict)
    result = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)


class FamilyMissionCompletion(models.Model):
    progress = models.ForeignKey(StudentCaseProgress, on_delete=models.CASCADE, related_name="family_completions")
    activity = models.ForeignKey(Activity, on_delete=models.PROTECT, related_name="family_completions")
    completed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="family_mission_completions")
    student = models.ForeignKey("classrooms.StudentProfile", on_delete=models.PROTECT)
    observation = models.CharField(max_length=500, blank=True)
    completed_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["progress", "activity"], name="unique_family_completion")]


class AuditLog(models.Model):
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    action = models.CharField(max_length=80)
    target_type = models.CharField(max_length=80)
    target_id = models.CharField(max_length=80)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        permissions = [("view_acv_audit", "Pode visualizar auditoria do ACV")]
