from django.core.exceptions import PermissionDenied, ValidationError
from django.db import IntegrityError, transaction

from classrooms.models import Enrollment
from classrooms.models import GuardianStudentRelationship
from learning.models import CaseRelease, CaseVersion
from learning.services.audit import audit
from notifications.models import Notification
from notifications.services import notify


def can_lead(user, classroom):
    return user.is_superuser or user.has_perm("learning.release_caseversion") or classroom.leaders.filter(pk=user.pk).exists()


@transaction.atomic
def release_case(*, version, classroom, actor, available_from, available_until=None):
    if version.status != CaseVersion.Status.PUBLISHED:
        raise ValidationError("Somente versões publicadas podem ser liberadas.")
    if not can_lead(actor, classroom):
        raise PermissionDenied("Você não lidera esta turma.")
    try:
        release = CaseRelease.objects.create(case_version=version, classroom=classroom, released_by=actor, available_from=available_from, available_until=available_until)
        release.full_clean()
    except IntegrityError as exc:
        raise ValidationError("Este Caso já foi liberado para a turma.") from exc
    audit(actor, "case_release.created", release)
    for enrollment in Enrollment.objects.filter(classroom=classroom, status=Enrollment.Status.ACTIVE).select_related("student__person"):
        user = getattr(enrollment.student.person, "user_account", None)
        if user:
            notify(user, Notification.Type.CASE_RELEASED, "Novo Caso disponível", version.learning_case.title, metadata={"release_id": release.pk})
        if version.stages.filter(activities__activity_type="FAMILY_MISSION").exists():
            guardian_ids = GuardianStudentRelationship.objects.filter(student=enrollment.student.person, status=GuardianStudentRelationship.Status.ACTIVE).values_list("guardian_id", flat=True)
            from accounts.models import User
            for guardian in User.objects.filter(person_id__in=guardian_ids, is_active=True):
                notify(guardian, Notification.Type.FAMILY_MISSION, "Missão familiar disponível", f"{enrollment.student.person.name} recebeu uma nova missão familiar.", metadata={"release_id": release.pk, "student_id": enrollment.student_id})
    return release
