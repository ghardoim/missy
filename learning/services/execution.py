from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.utils import timezone

from classrooms.models import Enrollment, GuardianStudentRelationship
from learning.models import ActivityProgress, ActivityAttempt, FamilyMissionCompletion, StudentCaseProgress
from learning.registry import activity_registry
from learning.services.audit import audit


def can_access_student(user, student, *, guardian=False, leader=False):
    if user.is_superuser:
        return True
    if user.person_id == student.person_id:
        return True
    if guardian and user.person_id and GuardianStudentRelationship.objects.filter(guardian_id=user.person_id, student_id=student.person_id, status=GuardianStudentRelationship.Status.ACTIVE).exists():
        return True
    if leader and Enrollment.objects.filter(student=student, status=Enrollment.Status.ACTIVE, classroom__leaders=user).exists():
        return True
    return False


def available_releases(student, at=None):
    at = at or timezone.now()
    classroom_ids = Enrollment.objects.filter(student=student, status=Enrollment.Status.ACTIVE).values("classroom_id")
    from learning.models import CaseRelease
    return CaseRelease.objects.filter(classroom_id__in=classroom_ids, status=CaseRelease.Status.ACTIVE, available_from__lte=at).filter(models.Q(available_until__isnull=True) | models.Q(available_until__gte=at))


def get_or_start_progress(release, student):
    if not release.is_available():
        raise PermissionDenied("A liberação não está disponível.")
    if not Enrollment.objects.filter(classroom=release.classroom, student=student, status=Enrollment.Status.ACTIVE).exists():
        raise PermissionDenied("Aluno não matriculado nesta turma.")
    first_stage = release.case_version.stages.first()
    progress, _ = StudentCaseProgress.objects.get_or_create(release=release, student=student, defaults={"current_stage": first_stage})
    if progress.status == StudentCaseProgress.Status.NOT_STARTED:
        progress.status = StudentCaseProgress.Status.IN_PROGRESS
        progress.started_at = timezone.now()
        progress.save(update_fields=["status", "started_at", "updated_at"])
    return progress


def _previous_requirements_met(progress, activity):
    required_ids = activity.stage.case_version.stages.filter(display_order__lt=activity.stage.display_order, activities__is_required=True).values_list("activities__id", flat=True)
    stage_required = activity.stage.activities.filter(display_order__lt=activity.display_order, is_required=True).values_list("id", flat=True)
    expected = set(required_ids) | set(stage_required)
    completed = set(progress.activity_progresses.filter(activity_id__in=expected, completed=True).values_list("activity_id", flat=True))
    return expected.issubset(completed)


def _completion_met(progress):
    version = progress.release.case_version
    required = version.stages.values_list("activities__id", flat=True).filter(activities__is_required=True)
    required_ids = set(required)
    completed_ids = set(progress.activity_progresses.filter(completed=True).values_list("activity_id", flat=True))
    config = version.completion_config or {"type": "ALL_REQUIRED"}
    kind = config.get("type", "ALL_REQUIRED")
    checks = {
        "ALL_REQUIRED": required_ids.issubset(completed_ids),
        "MIN_SCORE": progress.score >= float(config.get("value", 0)),
        "MIN_PERCENTAGE": progress.percentage >= float(config.get("value", 0)),
        "SPECIFIC_ACTIVITY": int(config.get("activity_id", 0)) in completed_ids,
        "FAMILY_MISSION": progress.family_completions.exists(),
    }
    if kind == "ALL":
        return all(_criterion(progress, item, required_ids, completed_ids) for item in config.get("criteria", []))
    return checks.get(kind, False)


def _criterion(progress, config, required_ids, completed_ids):
    kind = config.get("type")
    if kind == "ALL_REQUIRED": return required_ids.issubset(completed_ids)
    if kind == "MIN_SCORE": return progress.score >= float(config.get("value", 0))
    if kind == "MIN_PERCENTAGE": return progress.percentage >= float(config.get("value", 0))
    if kind == "SPECIFIC_ACTIVITY": return int(config.get("activity_id", 0)) in completed_ids
    if kind == "FAMILY_MISSION": return progress.family_completions.exists()
    return False


@transaction.atomic
def submit_response(*, progress, activity, user, response):
    progress = StudentCaseProgress.objects.select_for_update().select_related("student__person", "release__case_version").get(pk=progress.pk)
    if not can_access_student(user, progress.student):
        raise PermissionDenied("Você não pode responder por este aluno.")
    if activity.stage.case_version_id != progress.release.case_version_id:
        raise PermissionDenied("Atividade fora desta liberação.")
    if activity.activity_type == "FAMILY_MISSION":
        raise ValidationError("Use o fluxo autenticado de conclusão da missão familiar.")
    if not progress.release.is_available():
        progress.status = StudentCaseProgress.Status.EXPIRED
        progress.save(update_fields=["status", "updated_at"])
        raise PermissionDenied("A liberação expirou.")
    if not _previous_requirements_met(progress, activity):
        raise PermissionDenied("Conclua as atividades anteriores.")
    activity_progress, _ = ActivityProgress.objects.select_for_update().get_or_create(progress=progress, activity=activity)
    if activity.attempt_limit and activity_progress.attempts_count >= activity.attempt_limit:
        raise ValidationError("Limite de tentativas atingido.")
    result = activity_registry.get(activity.activity_type).evaluate(response, activity.evaluation_config)
    result["skill_tags"] = list(activity.competency_tags.values_list("code", flat=True))
    result["verse_references"] = list(activity.scripture_references.values_list("reference", flat=True))
    attempt = ActivityAttempt.objects.create(activity_progress=activity_progress, submitted_by=user, response=response, result=result)
    activity_progress.attempts_count += 1
    activity_progress.best_score = max(activity_progress.best_score, result["score"])
    if result["passed"]:
        activity_progress.completed = True
        activity_progress.completed_at = timezone.now()
    activity_progress.save()
    all_items = progress.activity_progresses.all()
    progress.score = sum(item.best_score for item in all_items)
    total = progress.release.case_version.stages.values_list("activities", flat=True).count()
    progress.percentage = (all_items.filter(completed=True).count() / total * 100) if total else 0
    from orion.services import process_attempt, complete_case
    process_attempt(activity_progress, result)
    completed_now = _completion_met(progress)
    if completed_now and progress.status != StudentCaseProgress.Status.COMPLETED:
        progress.status = StudentCaseProgress.Status.COMPLETED
        progress.completed_at = timezone.now()
        progress.save()
        complete_case(progress)
        from rewards.services import grant_case_rewards
        grant_case_rewards(progress)
        audit(user, "case_progress.completed", progress)
    else:
        progress.save(update_fields=["score", "percentage", "updated_at"])
    return attempt


@transaction.atomic
def complete_family_mission(*, progress, activity, user, observation=""):
    progress = StudentCaseProgress.objects.select_for_update().select_related("student__person", "release__classroom", "release__case_version").get(pk=progress.pk)
    if activity.activity_type != "FAMILY_MISSION" or activity.stage.case_version_id != progress.release.case_version_id:
        raise ValidationError("Atividade familiar inválida.")
    role = activity.public_config.get("completion_role", "ANY_ALLOWED")
    is_student = user.person_id == progress.student.person_id
    is_guardian = bool(user.person_id and GuardianStudentRelationship.objects.filter(guardian_id=user.person_id, student_id=progress.student.person_id, status=GuardianStudentRelationship.Status.ACTIVE).exists())
    is_leader = progress.release.classroom.leaders.filter(pk=user.pk).exists() or user.is_superuser
    allowed = {"STUDENT": is_student, "GUARDIAN": is_guardian, "LEADER": is_leader, "ANY_ALLOWED": is_student or is_guardian or is_leader}.get(role, False)
    if not allowed:
        raise PermissionDenied("Seu papel não pode concluir esta missão.")
    completion, _ = FamilyMissionCompletion.objects.get_or_create(progress=progress, activity=activity, defaults={"completed_by": user, "student": progress.student, "observation": observation[:500]})
    item, _ = ActivityProgress.objects.get_or_create(progress=progress, activity=activity)
    item.completed, item.best_score, item.completed_at = True, 100, completion.completed_at
    item.save()
    total = progress.release.case_version.stages.values_list("activities", flat=True).count()
    progress.percentage = (progress.activity_progresses.filter(completed=True).count() / total * 100) if total else 0
    if _completion_met(progress):
        progress.status, progress.completed_at = StudentCaseProgress.Status.COMPLETED, timezone.now()
        from rewards.services import grant_case_rewards
        grant_case_rewards(progress)
    progress.save()
    audit(user, "family_mission.completed", completion, student_id=progress.student_id)
    return completion


# Import local tardio evitado nas anotações acima.
from django.db import models
