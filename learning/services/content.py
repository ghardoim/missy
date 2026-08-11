from copy import deepcopy

from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone

from learning.models import Activity, CaseStage, CaseVersion, LearningCase
from learning.registry import activity_registry
from learning.services.audit import audit


def validate_version(version):
    errors = []
    stages = version.stages.prefetch_related("activities").all()
    if not stages:
        errors.append("A versão deve possuir ao menos uma etapa.")
    for stage in stages:
        if not stage.activities.exists():
            errors.append(f"A etapa ‘{stage.title}’ não possui atividades.")
        for activity in stage.activities.all():
            try:
                activity_registry.get(activity.activity_type).validate(activity.public_config, activity.evaluation_config)
            except ValidationError as exc:
                errors.extend([f"{activity.title}: {message}" for message in exc.messages])
    config = version.completion_config or {"type": "ALL_REQUIRED"}
    if config.get("type") not in {"ALL_REQUIRED", "MIN_SCORE", "MIN_PERCENTAGE", "SPECIFIC_ACTIVITY", "FAMILY_MISSION", "ALL"}:
        errors.append("Critério de conclusão inválido.")
    return errors


@transaction.atomic
def publish_version(version, actor):
    supplied_version = version
    version = CaseVersion.objects.select_for_update().get(pk=version.pk)
    if version.status != CaseVersion.Status.DRAFT:
        raise ValidationError("Somente rascunhos podem ser publicados.")
    errors = validate_version(version)
    if errors:
        raise ValidationError(errors)
    version.status = CaseVersion.Status.PUBLISHED
    version.published_by = actor
    version.published_at = timezone.now()
    version.save(update_fields=["status", "published_by", "published_at", "updated_at"])
    supplied_version.status = version.status
    supplied_version.published_by = actor
    supplied_version.published_at = version.published_at
    audit(actor, "case_version.published", version)
    return version


@transaction.atomic
def clone_version(source, actor, target_case=None):
    source = CaseVersion.objects.prefetch_related("stages__activities__competency_tags", "stages__activities__scripture_references").get(pk=source.pk)
    target_case = target_case or source.learning_case
    next_number = (target_case.versions.order_by("-version_number").values_list("version_number", flat=True).first() or 0) + 1
    clone = CaseVersion.objects.create(learning_case=target_case, version_number=next_number, completion_config=deepcopy(source.completion_config), created_by=actor)
    for stage in source.stages.all():
        new_stage = CaseStage.objects.create(case_version=clone, title=stage.title, description=stage.description, display_order=stage.display_order, is_required=stage.is_required, unlock_configuration=deepcopy(stage.unlock_configuration))
        for activity in stage.activities.all():
            new_activity = Activity.objects.create(stage=new_stage, activity_type=activity.activity_type, title=activity.title, instructions=activity.instructions, display_order=activity.display_order, is_required=activity.is_required, public_config=deepcopy(activity.public_config), evaluation_config=deepcopy(activity.evaluation_config), completion_config=deepcopy(activity.completion_config), attempt_limit=activity.attempt_limit, asset=activity.asset)
            new_activity.competency_tags.set(activity.competency_tags.all())
            new_activity.scripture_references.set(activity.scripture_references.all())
    audit(actor, "case_version.cloned", clone, source_id=source.pk)
    return clone


@transaction.atomic
def duplicate_case(source, actor):
    source = LearningCase.objects.get(pk=source.pk)
    base = f"{source.code}-COPY"
    code, counter = base, 2
    while LearningCase.objects.filter(code=code).exists():
        code, counter = f"{base}-{counter}", counter + 1
    clone = LearningCase.objects.create(code=code, title=f"{source.title} (cópia)", summary=source.summary, description=source.description, cover_asset=source.cover_asset, created_by=actor)
    for version in source.versions.all().order_by("version_number"):
        clone_version(version, actor, clone)
    audit(actor, "learning_case.duplicated", clone, source_id=source.pk)
    return clone
