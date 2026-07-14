from django.contrib import messages
from django.contrib.auth.decorators import login_required, permission_required
from django.core.exceptions import ValidationError
from django.db.models import Q
from django.http import FileResponse
import mimetypes
from django.shortcuts import get_object_or_404, redirect, render

from recognition.services.encoding import create_face_reference

from .forms import FaceReferenceUploadForm, PersonForm
from .models import FaceReference, Person


@permission_required("people.view_person", raise_exception=True)
def person_list(request):
    people = Person.objects.with_last_seen()
    query = request.GET.get("q", "").strip()
    person_type = request.GET.get("type", "")
    if query:
        people = people.filter(name__icontains=query)
    if person_type in Person.Type.values:
        people = people.filter(person_type=person_type)
    return render(request, "people/person_list.html", {"people": people, "query": query, "selected_type": person_type, "types": Person.Type.choices})


@permission_required("people.view_person", raise_exception=True)
def person_detail(request, pk):
    person = get_object_or_404(Person.objects.with_last_seen(), pk=pk)
    return render(request, "people/person_detail.html", {
        "person": person,
        "appearances": person.appearances.select_related("camera")[:50],
        "discipleships": person.discipleships.select_related("discipler"),
        "led_discipleships": person.assigned_discipleships.select_related("person"),
        "face_form": FaceReferenceUploadForm(),
    })


def _person_form(request, instance=None):
    form = PersonForm(request.POST or None, instance=instance)
    if request.method == "POST" and form.is_valid():
        person = form.save()
        messages.success(request, "Pessoa salva com sucesso.")
        return redirect("person_detail", pk=person.pk)
    return render(request, "people/person_form.html", {"form": form, "person": instance})


@permission_required("people.add_person", raise_exception=True)
def person_create(request):
    return _person_form(request)


@permission_required("people.change_person", raise_exception=True)
def person_update(request, pk):
    return _person_form(request, get_object_or_404(Person, pk=pk))


@permission_required("people.deactivate_person", raise_exception=True)
def person_deactivate(request, pk):
    person = get_object_or_404(Person, pk=pk)
    if request.method == "POST":
        person.is_active = False
        person.save(update_fields=["is_active", "updated_at"])
        messages.success(request, "Pessoa desativada.")
    return redirect("person_detail", pk=pk)


@permission_required("people.add_facereference", raise_exception=True)
def face_reference_add(request, pk):
    person = get_object_or_404(Person, pk=pk)
    form = FaceReferenceUploadForm(request.POST, request.FILES)
    if request.method == "POST" and form.is_valid():
        try:
            create_face_reference(person=person, uploaded_file=form.cleaned_data["image"])
            messages.success(request, "Referência facial adicionada.")
        except ValidationError as exc:
            messages.error(request, "; ".join(exc.messages))
    elif request.method == "POST":
        messages.error(request, "; ".join(message for errors in form.errors.values() for message in errors))
    return redirect("person_detail", pk=pk)


@permission_required("people.delete_facereference", raise_exception=True)
def face_reference_delete(request, pk):
    reference = get_object_or_404(FaceReference, pk=pk)
    person_id = reference.person_id
    if request.method == "POST":
        reference.image.delete(save=False)
        reference.delete()
        messages.success(request, "Referência facial removida.")
    return redirect("person_detail", pk=person_id)


@permission_required("people.view_facereference", raise_exception=True)
def face_reference_image(request, pk):
    reference = get_object_or_404(FaceReference, pk=pk)
    content_type = mimetypes.guess_type(reference.image.name)[0] or "application/octet-stream"
    return FileResponse(reference.image.open("rb"), content_type=content_type)
