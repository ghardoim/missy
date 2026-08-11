from django.db import transaction

from learning.services.audit import audit
from notifications.models import Notification
from notifications.services import notify
from .models import StudentReward


@transaction.atomic
def grant_case_rewards(progress):
    granted = []
    for link in progress.release.case_version.reward_links.select_related("reward"):
        item, created = StudentReward.objects.get_or_create(student=progress.student, reward=link.reward, progress=progress)
        if created:
            granted.append(item)
            audit(None, "reward.granted", item, student_id=progress.student_id)
            user = progress.student.person.user_account if hasattr(progress.student.person, "user_account") else None
            if user:
                notify(user, Notification.Type.REWARD_GRANTED, "Nova recompensa", f"Você conquistou {link.reward.name}.", metadata={"reward_id": link.reward_id})
    return granted
