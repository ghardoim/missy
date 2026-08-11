import logging

from .models import Notification, NotificationPreference
from .providers import NullPushProvider

logger = logging.getLogger(__name__)


def notify(recipient, notification_type, title, message, link="", metadata=None):
    if not recipient or not recipient.is_active:
        return None
    preference, _ = NotificationPreference.objects.get_or_create(user=recipient)
    if not preference.internal_enabled:
        return None
    notification = Notification.objects.create(recipient=recipient, notification_type=notification_type, title=title, message=message, link=link, metadata=metadata or {})
    if preference.push_enabled:
        try:
            NullPushProvider().send(notification)
        except Exception:
            logger.exception("Falha controlada no provider de notificação", extra={"notification_id": notification.pk})
    return notification

