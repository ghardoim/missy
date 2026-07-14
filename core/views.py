from datetime import timedelta

from django.contrib.auth.decorators import login_required, permission_required
from django.contrib import messages
from django.db.models import Max, Q
from django.shortcuts import redirect, render
from django.http import JsonResponse
from django.utils import timezone
from django.db import connection
from django.db.utils import DatabaseError
from django.conf import settings as django_settings
import redis

from cameras.models import Camera
from followups.models import Discipleship
from people.models import Ministry, Person, SmallGroup

from .forms import SystemSettingsForm
from .models import SystemSettings


def health(request):
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        redis.Redis.from_url(django_settings.REDIS_URL).ping()
    except (OSError, redis.RedisError, DatabaseError):
        return JsonResponse({"status": "unavailable"}, status=503)
    return JsonResponse({"status": "ok"})


@login_required
def dashboard(request):
    settings = SystemSettings.load()
    people = Person.objects.filter(is_active=True).annotate(last_seen_at=Max("appearances__detected_at"))
    cutoff = timezone.now() - timedelta(days=settings.default_absence_threshold_days)
    context = {
        "member_count": people.filter(person_type=Person.Type.MEMBER).count(),
        "visitor_count": people.filter(person_type=Person.Type.VISITOR).count(),
        "recent_people": people.filter(last_seen_at__isnull=False).order_by("-last_seen_at")[:8],
        "absent_people": people.filter(Q(last_seen_at__lt=cutoff) | Q(last_seen_at__isnull=True)).order_by("last_seen_at", "name")[:8],
        "pending_discipleships": Discipleship.objects.exclude(
            status__in=[Discipleship.Status.COMPLETED, Discipleship.Status.CANCELLED],
        ).select_related("person", "discipler")[:8],
        "cameras": Camera.objects.all(),
    }
    if request.user.has_perm("people.view_ministry"):
        context["ministries"] = Ministry.objects.all()
    if request.user.has_perm("people.view_smallgroup"):
        context["small_groups"] = SmallGroup.objects.all()
    return render(request, "core/dashboard.html", context)


@permission_required("core.change_systemsettings", raise_exception=True)
def settings_edit(request):
    instance = SystemSettings.load()
    form = SystemSettingsForm(request.POST or None, request.FILES or None, instance=instance)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Configurações atualizadas.")
        return redirect("settings_edit")
    return render(request, "core/settings_form.html", {"form": form})
