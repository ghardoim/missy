from django.contrib import messages
from django.contrib.auth.decorators import permission_required
from django.shortcuts import get_object_or_404, redirect, render

from .forms import DiscipleshipForm
from .models import Discipleship


@permission_required("followups.view_discipleship", raise_exception=True)
def discipleship_list(request):
    status = request.GET.get("status", "")
    discipleships = Discipleship.objects.select_related("person", "discipler")
    if status in Discipleship.Status.values:
        discipleships = discipleships.filter(status=status)
    return render(request, "followups/discipleship_list.html", {
        "discipleships": discipleships,
        "statuses": Discipleship.Status.choices,
        "selected_status": status,
    })


def _discipleship_form(request, instance=None):
    form = DiscipleshipForm(request.POST or None, instance=instance)
    if request.method == "POST" and form.is_valid():
        discipleship = form.save()
        messages.success(request, "Discipulado salvo.")
        return redirect("person_detail", pk=discipleship.person_id)
    return render(request, "followups/discipleship_form.html", {
        "form": form,
        "discipleship": instance,
    })


@permission_required("followups.add_discipleship", raise_exception=True)
def discipleship_create(request):
    initial = {"person": request.GET.get("person")}
    form = DiscipleshipForm(request.POST or None, initial=initial)
    if request.method == "POST" and form.is_valid():
        discipleship = form.save()
        messages.success(request, "Discipulado criado.")
        return redirect("person_detail", pk=discipleship.person_id)
    return render(request, "followups/discipleship_form.html", {"form": form})


@permission_required("followups.change_discipleship", raise_exception=True)
def discipleship_update(request, pk):
    return _discipleship_form(request, get_object_or_404(Discipleship, pk=pk))
