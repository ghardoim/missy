from django.contrib import messages
from django.contrib.auth.mixins import PermissionRequiredMixin
from django.urls import reverse
from django.views.generic import CreateView, DetailView, ListView, UpdateView

from .forms import EventForm
from .models import Event


class EventListView(PermissionRequiredMixin, ListView):
    permission_required = "events.view_event"
    model = Event
    template_name = "events/event_list.html"
    context_object_name = "events"


class EventDetailView(PermissionRequiredMixin, DetailView):
    permission_required = "events.view_event"
    model = Event
    template_name = "events/event_detail.html"
    context_object_name = "event"


class EventFormMixin:
    model = Event
    form_class = EventForm
    template_name = "events/event_form.html"

    def get_success_url(self):
        messages.success(self.request, "Evento salvo com sucesso.")
        return reverse("event_detail", kwargs={"pk": self.object.pk})


class EventCreateView(PermissionRequiredMixin, EventFormMixin, CreateView):
    permission_required = "events.add_event"


class EventUpdateView(PermissionRequiredMixin, EventFormMixin, UpdateView):
    permission_required = "events.change_event"
