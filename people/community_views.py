from django.contrib.auth.mixins import PermissionRequiredMixin
from django.urls import reverse
from django.views.generic import CreateView, DetailView, ListView, UpdateView

from .forms import MinistryForm, SmallGroupForm
from .models import Ministry, SmallGroup


class CommunityContextMixin:
    title = ""
    singular = ""
    list_url_name = ""
    create_url_name = ""
    detail_url_name = ""
    update_url_name = ""
    participant_relation = ""
    participant_label = ""
    add_permission = ""
    change_permission = ""

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context.update({
            "title": self.title,
            "singular": self.singular,
            "list_url_name": self.list_url_name,
            "create_url_name": self.create_url_name,
            "detail_url_name": self.detail_url_name,
            "update_url_name": self.update_url_name,
            "participant_relation": self.participant_relation,
            "participant_label": self.participant_label,
            "can_add": bool(self.add_permission and self.request.user.has_perm(self.add_permission)),
            "can_change": bool(self.change_permission and self.request.user.has_perm(self.change_permission)),
        })
        if hasattr(self, "object") and self.object is not None and self.participant_relation:
            context["participants"] = getattr(self.object, self.participant_relation).all()
        return context


class CommunitySuccessMixin:
    list_url_name = ""

    def get_success_url(self):
        return reverse(self.list_url_name)


class MinistryListView(PermissionRequiredMixin, CommunityContextMixin, ListView):
    permission_required = "people.view_ministry"
    model = Ministry
    template_name = "people/community_list.html"
    context_object_name = "communities"
    title = "Ministérios"
    singular = "ministério"
    list_url_name = "ministry_list"
    create_url_name = "ministry_create"
    detail_url_name = "ministry_detail"
    update_url_name = "ministry_update"
    participant_relation = "members"
    participant_label = "Membros"
    add_permission = "people.add_ministry"

    def get_queryset(self):
        return Ministry.objects.prefetch_related("leaders", "members")


class MinistryDetailView(PermissionRequiredMixin, CommunityContextMixin, DetailView):
    permission_required = "people.view_ministry"
    model = Ministry
    template_name = "people/community_detail.html"
    context_object_name = "community"
    title = "Ministério"
    singular = "ministério"
    list_url_name = "ministry_list"
    update_url_name = "ministry_update"
    participant_relation = "members"
    participant_label = "Membros"
    change_permission = "people.change_ministry"

    def get_queryset(self):
        return Ministry.objects.prefetch_related("leaders", "members")


class MinistryCreateView(PermissionRequiredMixin, CommunityContextMixin, CommunitySuccessMixin, CreateView):
    permission_required = "people.add_ministry"
    model = Ministry
    form_class = MinistryForm
    template_name = "people/community_form.html"
    title = "Novo ministério"
    singular = "ministério"
    list_url_name = "ministry_list"


class MinistryUpdateView(PermissionRequiredMixin, CommunityContextMixin, CommunitySuccessMixin, UpdateView):
    permission_required = "people.change_ministry"
    model = Ministry
    form_class = MinistryForm
    template_name = "people/community_form.html"
    title = "Editar ministério"
    singular = "ministério"
    list_url_name = "ministry_list"


class SmallGroupListView(PermissionRequiredMixin, CommunityContextMixin, ListView):
    permission_required = "people.view_smallgroup"
    model = SmallGroup
    template_name = "people/community_list.html"
    context_object_name = "communities"
    title = "Pequenos grupos"
    singular = "pequeno grupo"
    list_url_name = "small_group_list"
    create_url_name = "small_group_create"
    detail_url_name = "small_group_detail"
    update_url_name = "small_group_update"
    participant_relation = "participants"
    participant_label = "Participantes"
    add_permission = "people.add_smallgroup"

    def get_queryset(self):
        return SmallGroup.objects.prefetch_related("leaders", "participants")


class SmallGroupDetailView(PermissionRequiredMixin, CommunityContextMixin, DetailView):
    permission_required = "people.view_smallgroup"
    model = SmallGroup
    template_name = "people/community_detail.html"
    context_object_name = "community"
    title = "Pequeno grupo"
    singular = "pequeno grupo"
    list_url_name = "small_group_list"
    update_url_name = "small_group_update"
    participant_relation = "participants"
    participant_label = "Participantes"
    change_permission = "people.change_smallgroup"

    def get_queryset(self):
        return SmallGroup.objects.prefetch_related("leaders", "participants")


class SmallGroupCreateView(PermissionRequiredMixin, CommunityContextMixin, CommunitySuccessMixin, CreateView):
    permission_required = "people.add_smallgroup"
    model = SmallGroup
    form_class = SmallGroupForm
    template_name = "people/community_form.html"
    title = "Novo pequeno grupo"
    singular = "pequeno grupo"
    list_url_name = "small_group_list"


class SmallGroupUpdateView(PermissionRequiredMixin, CommunityContextMixin, CommunitySuccessMixin, UpdateView):
    permission_required = "people.change_smallgroup"
    model = SmallGroup
    form_class = SmallGroupForm
    template_name = "people/community_form.html"
    title = "Editar pequeno grupo"
    singular = "pequeno grupo"
    list_url_name = "small_group_list"
