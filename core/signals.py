from django.contrib.auth.models import Group, Permission
from django.db.models.signals import post_migrate
from django.dispatch import receiver


@receiver(post_migrate)
def create_initial_groups(sender, **kwargs) -> None:
    groups = {
        "Administrators": Permission.objects.all(),
        "Pastors": Permission.objects.filter(content_type__app_label__in=["people", "appearances", "followups", "cameras", "core", "events"]),
        "Leaders": Permission.objects.filter(content_type__app_label__in=["people", "appearances", "followups", "events"]),
        "Volunteers": Permission.objects.filter(codename__startswith="view_"),
    }
    for name, permissions in groups.items():
        group, _ = Group.objects.get_or_create(name=name)
        group.permissions.set(permissions)
