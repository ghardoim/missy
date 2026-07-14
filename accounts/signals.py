from django.contrib.auth.models import Group
from django.db.models.signals import post_save
from django.dispatch import receiver

from people.models import Person

from .models import User


@receiver(post_save, sender=User)
def ensure_superuser_is_member_leader(sender, instance: User, **kwargs) -> None:
    if not instance.is_superuser:
        return

    person = instance.person
    if person is None:
        person = Person.objects.create(
            name=instance.get_full_name().strip() or instance.username,
            person_type=Person.Type.MEMBER,
            email=instance.email,
        )
        User.objects.filter(pk=instance.pk).update(person=person)
        instance.person = person
    elif person.person_type != Person.Type.MEMBER:
        person.person_type = Person.Type.MEMBER
        person.save(update_fields=["person_type", "updated_at"])

    leaders, _ = Group.objects.get_or_create(name="Leaders")
    instance.groups.add(leaders)
