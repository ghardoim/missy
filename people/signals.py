from django.core.exceptions import ValidationError
from django.db.models.signals import m2m_changed
from django.dispatch import receiver

from .models import Ministry, Person, SmallGroup


def _ensure_members(*, instance, reverse: bool, pk_set: set[int], message: str) -> None:
    if reverse:
        invalid = instance.person_type != Person.Type.MEMBER
    else:
        invalid = Person.objects.filter(pk__in=pk_set).exclude(person_type=Person.Type.MEMBER).exists()
    if invalid:
        raise ValidationError(message)


@receiver(m2m_changed, sender=Ministry.leaders.through)
def validate_ministry_leaders(sender, instance, action, reverse, pk_set, **kwargs) -> None:
    if action == "pre_add":
        _ensure_members(
            instance=instance,
            reverse=reverse,
            pk_set=pk_set,
            message="Líderes de ministérios devem ser membros.",
        )


@receiver(m2m_changed, sender=Ministry.members.through)
def validate_ministry_members(sender, instance, action, reverse, pk_set, **kwargs) -> None:
    if action == "pre_add":
        _ensure_members(
            instance=instance,
            reverse=reverse,
            pk_set=pk_set,
            message="Ministérios aceitam somente membros.",
        )


@receiver(m2m_changed, sender=SmallGroup.leaders.through)
def validate_small_group_leaders(sender, instance, action, reverse, pk_set, **kwargs) -> None:
    if action == "pre_add":
        _ensure_members(
            instance=instance,
            reverse=reverse,
            pk_set=pk_set,
            message="Líderes de pequenos grupos devem ser membros.",
        )
