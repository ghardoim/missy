from django.contrib import messages
from django.contrib.auth import authenticate, login
from django.contrib.auth.decorators import login_required, permission_required
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.db.models import Count
from django.http import FileResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone

from classrooms.forms import ClassroomForm, EnrollmentForm, GuardianRelationshipForm, StudentAccessForm, StudentCreateForm
from classrooms.models import Classroom, Enrollment, GuardianStudentRelationship, StudentProfile
from notifications.models import Notification
from rewards.forms import RewardForm
from rewards.models import CaseVersionReward, Reward, StudentReward
from .forms import ActivityForm, AssetForm, CaseStageForm, CaseVersionForm, LearningCaseForm, ReleaseForm, RewardLinkForm
from .models import Activity, ActivityAttempt, Asset, AuditLog, CaseRelease, CaseStage, CaseVersion, LearningCase, StudentCaseProgress
from .registry import activity_registry
from .services.audit import audit
from .services.content import clone_version, duplicate_case, publish_version, validate_version
from .services.execution import can_access_student, complete_family_mission, get_or_start_progress, submit_response
from .services.releases import can_lead, release_case


def _form_view(request, form_class, template="acv/form.html", instance=None, success_url="acv_dashboard", title="", form_kwargs=None, on_save=None):
    kwargs = form_kwargs or {}
    if instance is not None:
        kwargs["instance"] = instance
    form = form_class(request.POST or None, request.FILES or None, **kwargs)
    if request.method == "POST" and form.is_valid():
        obj = on_save(form) if on_save else form.save()
        messages.success(request, "Dados salvos com sucesso.")
        return redirect(success_url(obj) if callable(success_url) else success_url)
    return render(request, template, {"form": form, "title": title, "object": instance})


@login_required
def acv_dashboard(request):
    person = request.user.person
    student = StudentProfile.objects.filter(person=person).first() if person else None
    guardian_count = GuardianStudentRelationship.objects.filter(guardian=person, status=GuardianStudentRelationship.Status.ACTIVE).count() if person else 0
    context = {
        "case_count": LearningCase.objects.count(), "published_count": CaseVersion.objects.filter(status=CaseVersion.Status.PUBLISHED).count(),
        "classroom_count": Classroom.objects.filter(status=Classroom.Status.ACTIVE).count(), "student_count": StudentProfile.objects.count(),
        "student": student, "guardian_count": guardian_count,
        "leader_classrooms": Classroom.objects.filter(leaders=request.user, status=Classroom.Status.ACTIVE).distinct(),
        "notifications": request.user.acv_notifications.all()[:6],
    }
    return render(request, "acv/dashboard.html", context)


def student_login(request):
    if request.user.is_authenticated:
        return redirect("acv_dashboard")
    form = StudentAccessForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        identifier = form.cleaned_data["access_identifier"].casefold()
        profile = StudentProfile.objects.filter(access_identifier=identifier, simplified_access_enabled=True).first()
        user = authenticate(request, username=identifier, password=form.cleaned_data["pin"])
        if profile and user and user.person_id == profile.person_id:
            login(request, user)
            return redirect("student_dashboard")
        form.add_error(None, "Identificador ou PIN inválido.")
    return render(request, "acv/student_login.html", {"form": form})


@permission_required("classrooms.add_studentprofile", raise_exception=True)
def student_create(request):
    def save(form):
        obj = form.save(); audit(request.user, "student.created", obj); return obj
    return _form_view(request, StudentCreateForm, title="Cadastrar aluno", success_url="student_list", on_save=save)


@permission_required("classrooms.view_studentprofile", raise_exception=True)
def student_list(request):
    students = StudentProfile.objects.select_related("person", "person__user_account").annotate(case_count=Count("case_progresses"))
    return render(request, "acv/student_list.html", {"students": students})


@permission_required("classrooms.add_guardianstudentrelationship", raise_exception=True)
def relationship_create(request):
    def save(form):
        obj = form.save(); audit(request.user, "guardian_relationship.created", obj); return obj
    return _form_view(request, GuardianRelationshipForm, title="Criar vínculo familiar", success_url="student_list", on_save=save)


@permission_required("classrooms.view_classroom", raise_exception=True)
def classroom_list(request):
    classrooms = Classroom.objects.prefetch_related("leaders").annotate(student_count=Count("enrollments"))
    return render(request, "acv/classroom_list.html", {"classrooms": classrooms})


@permission_required("classrooms.add_classroom", raise_exception=True)
def classroom_create(request):
    def save(form):
        obj = form.save(); audit(request.user, "classroom.created", obj); return obj
    return _form_view(request, ClassroomForm, title="Criar turma", success_url=lambda obj: reverse("classroom_detail", args=[obj.pk]), on_save=save)


@permission_required("classrooms.change_classroom", raise_exception=True)
def classroom_update(request, pk):
    obj = get_object_or_404(Classroom, pk=pk)
    def save(form):
        saved = form.save(); audit(request.user, "classroom.updated", saved); return saved
    return _form_view(request, ClassroomForm, instance=obj, title="Editar turma", success_url=lambda item: reverse("classroom_detail", args=[item.pk]), on_save=save)


@permission_required("classrooms.view_classroom", raise_exception=True)
def classroom_detail(request, pk):
    classroom = get_object_or_404(Classroom.objects.prefetch_related("leaders", "enrollments__student__person"), pk=pk)
    if not (request.user.is_superuser or request.user.has_perm("classrooms.change_classroom") or classroom.leaders.filter(pk=request.user.pk).exists()):
        raise PermissionDenied
    form = EnrollmentForm(request.POST or None, classroom=classroom)
    if request.method == "POST" and form.is_valid():
        enrollment = form.save(commit=False); enrollment.classroom = classroom; enrollment.save()
        audit(request.user, "enrollment.created", enrollment)
        return redirect("classroom_detail", pk=pk)
    progresses = StudentCaseProgress.objects.filter(release__classroom=classroom).select_related("student__person", "release__case_version__learning_case")
    return render(request, "acv/classroom_detail.html", {"classroom": classroom, "form": form, "progresses": progresses})


@permission_required("classrooms.change_enrollment", raise_exception=True)
def enrollment_toggle(request, pk):
    enrollment = get_object_or_404(Enrollment.objects.select_related("classroom"), pk=pk)
    if request.method == "POST":
        enrollment.status = Enrollment.Status.INACTIVE if enrollment.status == Enrollment.Status.ACTIVE else Enrollment.Status.ACTIVE
        enrollment.ended_at = timezone.now() if enrollment.status == Enrollment.Status.INACTIVE else None
        enrollment.save(update_fields=["status", "ended_at"])
        audit(request.user, "enrollment.status_changed", enrollment, status=enrollment.status)
    return redirect("classroom_detail", pk=enrollment.classroom_id)


@permission_required("learning.view_learningcase", raise_exception=True)
def case_list(request):
    return render(request, "acv/case_list.html", {"cases": LearningCase.objects.prefetch_related("versions")})


@permission_required("learning.add_learningcase", raise_exception=True)
def case_create(request):
    def save(form):
        obj = form.save(commit=False); obj.created_by = request.user; obj.save(); audit(request.user, "learning_case.created", obj); return obj
    return _form_view(request, LearningCaseForm, title="Criar Caso", success_url=lambda obj: reverse("case_detail", args=[obj.pk]), on_save=save)


@permission_required("learning.change_learningcase", raise_exception=True)
def case_update(request, pk):
    case = get_object_or_404(LearningCase, pk=pk)
    def save(form):
        obj = form.save(); audit(request.user, "learning_case.updated", obj); return obj
    return _form_view(request, LearningCaseForm, instance=case, title="Editar Caso", success_url=lambda obj: reverse("case_detail", args=[obj.pk]), on_save=save)


@permission_required("learning.view_learningcase", raise_exception=True)
def case_detail(request, pk):
    case = get_object_or_404(LearningCase.objects.prefetch_related("versions"), pk=pk)
    return render(request, "acv/case_detail.html", {"case": case})


@permission_required("learning.duplicate_learningcase", raise_exception=True)
def case_duplicate(request, pk):
    if request.method == "POST":
        clone = duplicate_case(get_object_or_404(LearningCase, pk=pk), request.user)
        return redirect("case_detail", pk=clone.pk)
    return redirect("case_detail", pk=pk)


@permission_required("learning.add_caseversion", raise_exception=True)
def version_create(request, case_pk):
    case = get_object_or_404(LearningCase, pk=case_pk)
    def save(form):
        obj = form.save(commit=False); obj.learning_case = case; obj.created_by = request.user
        obj.version_number = (case.versions.order_by("-version_number").values_list("version_number", flat=True).first() or 0) + 1
        obj.save(); audit(request.user, "case_version.created", obj); return obj
    return _form_view(request, CaseVersionForm, title="Criar versão", success_url=lambda obj: reverse("version_detail", args=[obj.pk]), on_save=save)


@permission_required("learning.view_caseversion", raise_exception=True)
def version_detail(request, pk):
    version = get_object_or_404(CaseVersion.objects.select_related("learning_case").prefetch_related("stages__activities", "reward_links__reward"), pk=pk)
    return render(request, "acv/version_detail.html", {"version": version, "validation_errors": validate_version(version), "activity_types": Activity.Type.choices})


@permission_required("learning.change_caseversion", raise_exception=True)
def version_update(request, pk):
    version = get_object_or_404(CaseVersion, pk=pk, status=CaseVersion.Status.DRAFT)
    return _form_view(request, CaseVersionForm, instance=version, title="Editar critérios de conclusão", success_url=lambda obj: reverse("version_detail", args=[obj.pk]))


@permission_required("learning.add_caseversion", raise_exception=True)
def version_clone(request, pk):
    if request.method == "POST":
        clone = clone_version(get_object_or_404(CaseVersion, pk=pk), request.user)
        return redirect("version_detail", pk=clone.pk)
    return redirect("version_detail", pk=pk)


@permission_required("learning.publish_caseversion", raise_exception=True)
def version_publish(request, pk):
    version = get_object_or_404(CaseVersion, pk=pk)
    if request.method == "POST":
        try:
            publish_version(version, request.user); messages.success(request, "Versão publicada e congelada.")
        except ValidationError as exc:
            messages.error(request, "; ".join(exc.messages))
    return redirect("version_detail", pk=pk)


@permission_required("learning.add_casestage", raise_exception=True)
def stage_create(request, version_pk):
    version = get_object_or_404(CaseVersion, pk=version_pk)
    def save(form):
        obj = form.save(commit=False); obj.case_version = version; obj.save(); return obj
    return _form_view(request, CaseStageForm, title="Criar etapa", success_url=lambda obj: reverse("version_detail", args=[version.pk]), on_save=save)


@permission_required("learning.change_casestage", raise_exception=True)
def stage_update(request, pk):
    stage = get_object_or_404(CaseStage, pk=pk)
    return _form_view(request, CaseStageForm, instance=stage, title="Editar etapa", success_url=lambda obj: reverse("version_detail", args=[stage.case_version_id]))


@permission_required("learning.add_activity", raise_exception=True)
def activity_create(request, stage_pk):
    stage = get_object_or_404(CaseStage, pk=stage_pk)
    initial_type = request.GET.get("type")
    form = ActivityForm(request.POST or None, initial={"activity_type": initial_type} if initial_type in Activity.Type.values else None)
    if request.method == "POST" and form.is_valid():
        activity = form.save(commit=False); activity.stage = stage
        try:
            activity.save(); form.save_m2m(); messages.success(request, "Atividade criada.")
            return redirect("version_detail", pk=stage.case_version_id)
        except ValidationError as exc:
            form.add_error(None, exc)
    return render(request, "acv/activity_form.html", {"form": form, "title": "Criar atividade", "selected_type": initial_type})


@permission_required("learning.change_activity", raise_exception=True)
def activity_update(request, pk):
    activity = get_object_or_404(Activity, pk=pk)
    return _form_view(request, ActivityForm, instance=activity, template="acv/activity_form.html", title="Editar atividade", success_url=lambda obj: reverse("version_detail", args=[activity.stage.case_version_id]))


@login_required
@transaction.atomic
def move_item(request, kind, pk, direction):
    if request.method != "POST" or direction not in {"up", "down"}:
        raise PermissionDenied
    model = CaseStage if kind == "stage" else Activity if kind == "activity" else None
    permission = "learning.change_casestage" if kind == "stage" else "learning.change_activity"
    if not model or not request.user.has_perm(permission):
        raise PermissionDenied
    item = get_object_or_404(model.objects.select_for_update(), pk=pk)
    if kind == "stage":
        siblings, version_id = item.case_version.stages, item.case_version_id
    else:
        siblings, version_id = item.stage.activities, item.stage.case_version_id
    target = siblings.filter(display_order__lt=item.display_order).order_by("-display_order").first() if direction == "up" else siblings.filter(display_order__gt=item.display_order).order_by("display_order").first()
    if target:
        old, target_original = item.display_order, target.display_order
        item.display_order = 1000000000; item.save(update_fields=["display_order"])
        target.display_order = old; target.save(update_fields=["display_order"])
        item.display_order = target_original
        item.save(update_fields=["display_order"])
    return redirect("version_detail", pk=version_id)


@permission_required("learning.view_caseversion", raise_exception=True)
def version_preview(request, pk):
    version = get_object_or_404(CaseVersion.objects.prefetch_related("stages__activities__asset"), pk=pk)
    stages = [{"stage": stage, "activities": [activity_registry.get(a.activity_type).public_data(a) for a in stage.activities.all()]} for stage in version.stages.all()]
    return render(request, "acv/preview.html", {"version": version, "stages": stages})


@permission_required("learning.add_caserelease", raise_exception=True)
def release_create(request):
    form = ReleaseForm(request.POST or None, user=request.user)
    if request.method == "POST" and form.is_valid():
        try:
            release_case(version=form.cleaned_data["case_version"], classroom=form.cleaned_data["classroom"], actor=request.user, available_from=form.cleaned_data["available_from"], available_until=form.cleaned_data["available_until"])
            messages.success(request, "Caso liberado para a turma."); return redirect("release_list")
        except (ValidationError, PermissionDenied) as exc:
            form.add_error(None, exc)
    return render(request, "acv/form.html", {"form": form, "title": "Liberar Caso"})


@permission_required("learning.view_caserelease", raise_exception=True)
def release_list(request):
    releases = CaseRelease.objects.select_related("case_version__learning_case", "classroom", "released_by")
    if not request.user.is_superuser and not request.user.has_perm("learning.release_caseversion"):
        releases = releases.filter(classroom__leaders=request.user)
    return render(request, "acv/release_list.html", {"releases": releases})


@permission_required("learning.add_asset", raise_exception=True)
def asset_create(request):
    return _form_view(request, AssetForm, title="Enviar asset", success_url="asset_list", on_save=lambda form: form.save(actor=request.user))


@permission_required("learning.view_asset", raise_exception=True)
def asset_list(request):
    return render(request, "acv/asset_list.html", {"assets": Asset.objects.all()})


@login_required
def asset_download(request, pk):
    asset = get_object_or_404(Asset, pk=pk, status=Asset.Status.ACTIVE)
    allowed = request.user.has_perm("learning.view_asset")
    if request.user.person_id:
        allowed = allowed or asset.activities.filter(stage__case_version__releases__student_progresses__student__person_id=request.user.person_id).exists()
        allowed = allowed or asset.activities.filter(activity_type=Activity.Type.FAMILY_MISSION, stage__case_version__releases__student_progresses__student__person__student_guardian_relationships__guardian_id=request.user.person_id).exists()
    allowed = allowed or asset.activities.filter(stage__case_version__releases__classroom__leaders=request.user).exists()
    if not allowed:
        raise PermissionDenied
    return FileResponse(asset.file.open("rb"), as_attachment=True, filename=asset.original_filename, content_type=asset.mime_type)


@permission_required("rewards.add_reward", raise_exception=True)
def reward_create(request):
    return _form_view(request, RewardForm, title="Cadastrar recompensa", success_url="reward_list")


@permission_required("rewards.view_reward", raise_exception=True)
def reward_list(request):
    return render(request, "acv/reward_list.html", {"rewards": Reward.objects.all()})


@permission_required("rewards.add_caseversionreward", raise_exception=True)
def version_rewards(request, pk):
    version = get_object_or_404(CaseVersion, pk=pk)
    form = RewardLinkForm(request.POST or None, initial={"rewards": version.reward_links.values_list("reward_id", flat=True)})
    if request.method == "POST" and form.is_valid():
        if not version.is_editable:
            raise PermissionDenied("Recompensas de versão publicada são imutáveis.")
        CaseVersionReward.objects.filter(case_version=version).delete()
        CaseVersionReward.objects.bulk_create([CaseVersionReward(case_version=version, reward=r) for r in form.cleaned_data["rewards"]])
        return redirect("version_detail", pk=pk)
    return render(request, "acv/form.html", {"form": form, "title": "Recompensas da versão"})


@permission_required("learning.view_acv_audit", raise_exception=True)
def audit_list(request):
    return render(request, "acv/audit_list.html", {"logs": AuditLog.objects.select_related("actor")[:500]})


def _own_student(request):
    if not request.user.is_authenticated or not request.user.person_id:
        raise PermissionDenied
    return get_object_or_404(StudentProfile, person_id=request.user.person_id, simplified_access_enabled=True)


@login_required
def student_dashboard(request):
    student = _own_student(request)
    classroom_ids = Enrollment.objects.filter(student=student, status=Enrollment.Status.ACTIVE).values("classroom_id")
    now = timezone.now()
    releases = CaseRelease.objects.filter(classroom_id__in=classroom_ids, status=CaseRelease.Status.ACTIVE, available_from__lte=now).select_related("case_version__learning_case", "classroom")
    releases = releases.filter(available_until__isnull=True) | releases.filter(available_until__gte=now)
    return render(request, "acv/student_dashboard.html", {"student": student, "releases": releases.distinct(), "progresses": student.case_progresses.select_related("release__case_version__learning_case"), "recommendations": student.recommendations.filter(status="ACTIVE")})


@login_required
def student_case(request, release_pk):
    student = _own_student(request)
    release = get_object_or_404(CaseRelease.objects.select_related("case_version__learning_case", "classroom").prefetch_related("case_version__stages__activities"), pk=release_pk)
    progress = get_or_start_progress(release, student)
    return render(request, "acv/student_case.html", {"student": student, "release": release, "progress": progress})


@login_required
def student_activity(request, progress_pk, activity_pk):
    student = _own_student(request)
    progress = get_object_or_404(StudentCaseProgress, pk=progress_pk, student=student)
    activity = get_object_or_404(Activity, pk=activity_pk, stage__case_version=progress.release.case_version)
    result = None
    if request.method == "POST":
        try:
            if activity.activity_type == Activity.Type.FAMILY_MISSION:
                complete_family_mission(progress=progress, activity=activity, user=request.user, observation=request.POST.get("text", ""))
                result = {"passed": True, "score": 100, "feedback": "Missão familiar concluída."}
            else:
                response = {"option_ids": request.POST.getlist("option_ids"), "text": request.POST.get("text", "")}
                attempt = submit_response(progress=progress, activity=activity, user=request.user, response=response)
                result = attempt.result
        except (ValidationError, PermissionDenied) as exc:
            messages.error(request, "; ".join(getattr(exc, "messages", [str(exc)])))
    public_activity = activity_registry.get(activity.activity_type).public_data(activity)
    return render(request, "acv/student_activity.html", {"progress": progress, "activity": public_activity, "result": result})


@login_required
def dossier(request, student_pk=None):
    student = get_object_or_404(StudentProfile.objects.select_related("person"), pk=student_pk) if student_pk else _own_student(request)
    if not can_access_student(request.user, student, guardian=True, leader=True):
        raise PermissionDenied
    return render(request, "acv/dossier.html", {"student": student, "progresses": student.case_progresses.select_related("release__case_version__learning_case"), "rewards": StudentReward.objects.filter(student=student).select_related("reward", "progress__release__case_version__learning_case"), "recommendations": student.recommendations.all()})


@login_required
def progress_review(request, pk):
    progress = get_object_or_404(StudentCaseProgress.objects.select_related("student__person", "release__classroom", "release__case_version__learning_case"), pk=pk)
    if not can_access_student(request.user, progress.student, guardian=False, leader=True):
        raise PermissionDenied
    attempts = ActivityAttempt.objects.filter(activity_progress__progress=progress).select_related("activity_progress__activity", "submitted_by")
    return render(request, "acv/progress_review.html", {"progress": progress, "attempts": attempts, "recommendations": progress.recommendations.all()})


@login_required
def family_dashboard(request):
    if not request.user.person_id:
        raise PermissionDenied
    relationships = GuardianStudentRelationship.objects.filter(guardian_id=request.user.person_id, status=GuardianStudentRelationship.Status.ACTIVE).select_related("student__student_profile")
    students = StudentProfile.objects.filter(person_id__in=relationships.values("student_id")).select_related("person")
    missions = Activity.objects.filter(activity_type=Activity.Type.FAMILY_MISSION, stage__case_version__releases__student_progresses__student__in=students).select_related("stage__case_version__learning_case").distinct()
    return render(request, "acv/family_dashboard.html", {"students": students, "missions": missions})


@login_required
def family_mission_complete(request, progress_pk, activity_pk):
    progress = get_object_or_404(StudentCaseProgress, pk=progress_pk)
    activity = get_object_or_404(Activity, pk=activity_pk)
    if request.method == "POST":
        try:
            complete_family_mission(progress=progress, activity=activity, user=request.user, observation=request.POST.get("observation", ""))
            messages.success(request, "Missão familiar concluída.")
        except (ValidationError, PermissionDenied) as exc:
            messages.error(request, "; ".join(getattr(exc, "messages", [str(exc)])))
    return redirect("family_dashboard")


@login_required
def notification_list(request):
    if request.method == "POST":
        request.user.acv_notifications.filter(pk=request.POST.get("notification_id")).update(is_read=True)
    return render(request, "acv/notification_list.html", {"notifications": request.user.acv_notifications.all()})
