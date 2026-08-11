from learning.models import AuditLog


def audit(actor, action, target, **metadata):
    return AuditLog.objects.create(
        actor=actor if getattr(actor, "is_authenticated", False) else None,
        action=action,
        target_type=target._meta.label,
        target_id=str(target.pk),
        metadata=metadata,
    )

