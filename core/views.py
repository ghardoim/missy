import calendar
from datetime import date, datetime, timedelta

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
from events.models import Event
from followups.models import Discipleship
from people.models import Ministry, Person, SmallGroup

from .forms import SystemSettingsForm
from .models import SystemSettings


MONTH_NAMES = (
    "",
    "Janeiro",
    "Fevereiro",
    "Março",
    "Abril",
    "Maio",
    "Junho",
    "Julho",
    "Agosto",
    "Setembro",
    "Outubro",
    "Novembro",
    "Dezembro",
)


def _calendar_context(request) -> dict:
    today = timezone.localdate()
    try:
        selected_month = datetime.strptime(request.GET.get("month", ""), "%Y-%m").date()
    except ValueError:
        selected_month = today.replace(day=1)

    month_start = selected_month.replace(day=1)
    if month_start.month == 12:
        next_month = date(month_start.year + 1, 1, 1)
    else:
        next_month = date(month_start.year, month_start.month + 1, 1)
    month_end = next_month - timedelta(days=1)

    if month_start.month == 1:
        previous_month = date(month_start.year - 1, 12, 1)
    else:
        previous_month = date(month_start.year, month_start.month - 1, 1)

    events_by_date: dict[date, list[Event]] = {}
    events = Event.objects.filter(
        is_active=True,
        starts_at__date__range=(month_start, month_end),
    ).order_by("starts_at", "title")
    for event in events:
        event_date = timezone.localtime(event.starts_at).date()
        events_by_date.setdefault(event_date, []).append(event)

    weeks = [
        [
            {
                "date": day,
                "in_month": day.month == month_start.month,
                "events": events_by_date.get(day, []),
            }
            for day in week
        ]
        for week in calendar.Calendar(firstweekday=6).monthdatescalendar(
            month_start.year,
            month_start.month,
        )
    ]

    return {
        "calendar_title": f"{MONTH_NAMES[month_start.month]} de {month_start.year}",
        "calendar_weeks": weeks,
        "calendar_today": today,
        "calendar_previous_month": previous_month.strftime("%Y-%m"),
        "calendar_next_month": next_month.strftime("%Y-%m"),
    }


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
    if request.user.has_perm("events.view_event"):
        context.update(_calendar_context(request))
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
