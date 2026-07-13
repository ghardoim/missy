from django.contrib import messages
from django.contrib.auth.decorators import permission_required
from django.shortcuts import get_object_or_404, redirect, render

from .forms import FollowUpForm
from .models import FollowUp


@permission_required("followups.view_followup", raise_exception=True)
def followup_list(request):
    status = request.GET.get("status", "")
    followups = FollowUp.objects.select_related("person", "assigned_to")
    if status in FollowUp.Status.values:
        followups = followups.filter(status=status)
    return render(request, "followups/followup_list.html", {"followups": followups, "statuses": FollowUp.Status.choices, "selected_status": status})


def _followup_form(request, instance=None):
    form = FollowUpForm(request.POST or None, instance=instance)
    if request.method == "POST" and form.is_valid():
        followup = form.save()
        messages.success(request, "Acompanhamento salvo.")
        return redirect("person_detail", pk=followup.person_id)
    return render(request, "followups/followup_form.html", {"form": form, "followup": instance})


@permission_required("followups.add_followup", raise_exception=True)
def followup_create(request):
    initial = {"person": request.GET.get("person")}
    form = FollowUpForm(request.POST or None, initial=initial)
    if request.method == "POST" and form.is_valid():
        followup = form.save()
        messages.success(request, "Acompanhamento criado.")
        return redirect("person_detail", pk=followup.person_id)
    return render(request, "followups/followup_form.html", {"form": form})


@permission_required("followups.change_followup", raise_exception=True)
def followup_update(request, pk):
    return _followup_form(request, get_object_or_404(FollowUp, pk=pk))
