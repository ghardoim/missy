from django.contrib.auth.models import Group, Permission
from django.db.models.signals import post_migrate
from django.dispatch import receiver


@receiver(post_migrate)
def create_initial_groups(sender, **kwargs) -> None:
    acv_apps = ["classrooms", "learning", "orion", "rewards", "notifications"]
    legacy_pastor_apps = ["people", "appearances", "followups", "cameras", "core", "events"]
    legacy_leader_apps = ["people", "appearances", "followups", "events"]
    family_student_views = [
        "view_learningcase", "view_caseversion", "view_casestage", "view_activity",
        "view_caserelease", "view_studentcaseprogress", "view_activityprogress",
        "view_reward", "view_studentreward", "view_recommendation", "view_notification",
    ]
    groups = {
        "Administrators": Permission.objects.all(),
        "Pastors": Permission.objects.filter(content_type__app_label__in=legacy_pastor_apps + acv_apps),
        "Leaders": Permission.objects.filter(content_type__app_label__in=legacy_leader_apps + acv_apps).exclude(codename__in=["publish_caseversion", "delete_learningcase", "delete_caseversion"]),
        "Volunteers": Permission.objects.filter(codename__startswith="view_"),
        "Guardians": Permission.objects.filter(content_type__app_label__in=acv_apps, codename__in=family_student_views),
        "Students": Permission.objects.filter(content_type__app_label__in=acv_apps, codename__in=family_student_views),
    }
    for name, permissions in groups.items():
        group, _ = Group.objects.get_or_create(name=name)
        # Nunca remove permissões existentes de instalações atualizadas.
        group.permissions.add(*permissions)
