from django.conf import settings
from django.db.models import Avg, FloatField
from django.db.models.functions import Cast

from learning.models import ActivityAttempt
from notifications.models import Notification
from notifications.services import notify
from .models import Recommendation


def _upsert(progress, kind, key, title, message, metadata=None):
    recommendation, created = Recommendation.objects.get_or_create(
        student=progress.student, progress=progress, kind=kind, key=key,
        defaults={"title": title, "message": message, "metadata": metadata or {}},
    )
    if not created:
        recommendation.occurrences += 1
        recommendation.status = Recommendation.Status.ACTIVE
        recommendation.title = title
        recommendation.message = message
        recommendation.metadata = metadata or recommendation.metadata
        recommendation.resolved_at = None
        recommendation.save()
    elif hasattr(progress.student.person, "user_account"):
        notify(progress.student.person.user_account, Notification.Type.RECOMMENDATION, title, message, metadata={"recommendation_id": recommendation.pk})
    return recommendation


def process_attempt(activity_progress, result):
    progress = activity_progress.progress
    activity = activity_progress.activity
    threshold = getattr(settings, "ACV_ORION_ERROR_THRESHOLD", 2)
    if result.get("passed"):
        return []
    created = []
    failed = ActivityAttempt.objects.filter(activity_progress__progress=progress, result__passed=False)
    for reference in activity.scripture_references.all():
        count = failed.filter(activity_progress__activity__scripture_references=reference).count()
        if count >= threshold:
            created.append(_upsert(progress, Recommendation.Kind.REPEATED_REFERENCE, f"reference:{reference.pk}", "Revise uma referência", f"Reserve um tempo para revisar {reference.reference}.", {"reference": reference.reference}))
    competence_limit = getattr(settings, "ACV_ORION_COMPETENCY_THRESHOLD", 60)
    for tag in activity.competency_tags.all():
        attempts = ActivityAttempt.objects.filter(activity_progress__progress=progress, activity_progress__activity__competency_tags=tag)
        average = attempts.aggregate(value=Avg(Cast("result__score", FloatField())))["value"]
        if average is not None and average < competence_limit:
            created.append(_upsert(progress, Recommendation.Kind.LOW_COMPETENCY, f"competency:{tag.pk}", "Reforce uma competência", f"Pratique mais atividades de {tag.name}.", {"competency": tag.code, "average": average}))
    return created


def complete_case(progress):
    active = progress.recommendations.filter(status=Recommendation.Status.ACTIVE)
    if active.exists():
        return _upsert(progress, Recommendation.Kind.CASE_REVIEW, "case-review", "Revisão recomendada", "Você concluiu o Caso. Revise as recomendações ativas para consolidar o aprendizado.")
    return None
