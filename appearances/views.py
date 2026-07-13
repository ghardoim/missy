from datetime import datetime, time

from django.contrib.auth.decorators import permission_required
from django.shortcuts import render
from django.utils import timezone

from cameras.models import Camera
from people.models import Person

from .models import Appearance


@permission_required("appearances.view_appearance", raise_exception=True)
def appearance_list(request):
    appearances = Appearance.objects.select_related("person", "camera")
    person_id = request.GET.get("person", "")
    camera_id = request.GET.get("camera", "")
    date_from = request.GET.get("from", "")
    date_to = request.GET.get("to", "")
    if person_id.isdigit():
        appearances = appearances.filter(person_id=person_id)
    if camera_id.isdigit():
        appearances = appearances.filter(camera_id=camera_id)
    try:
        if date_from:
            start = timezone.make_aware(datetime.combine(datetime.fromisoformat(date_from).date(), time.min))
            appearances = appearances.filter(detected_at__gte=start)
        if date_to:
            end = timezone.make_aware(datetime.combine(datetime.fromisoformat(date_to).date(), time.max))
            appearances = appearances.filter(detected_at__lte=end)
    except ValueError:
        pass
    return render(request, "appearances/appearance_list.html", {
        "appearances": appearances[:500],
        "people": Person.objects.filter(is_active=True),
        "cameras": Camera.objects.all(),
        "filters": request.GET,
    })
