from django.conf import settings
from django.db import models


class Notification(models.Model):
    class Type(models.TextChoices):
        CASE_RELEASED = "CASE_RELEASED", "Caso liberado"
        FAMILY_MISSION = "FAMILY_MISSION", "Missão familiar"
        RECOMMENDATION = "RECOMMENDATION", "Recomendação"
        REWARD_GRANTED = "REWARD_GRANTED", "Recompensa concedida"

    recipient = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="acv_notifications")
    notification_type = models.CharField(max_length=30, choices=Type.choices)
    title = models.CharField(max_length=200)
    message = models.TextField()
    link = models.CharField(max_length=300, blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class NotificationPreference(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="acv_notification_preferences")
    internal_enabled = models.BooleanField(default=True)
    push_enabled = models.BooleanField(default=False)

