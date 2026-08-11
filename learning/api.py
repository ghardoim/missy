from django.contrib.auth import authenticate, login
from django.core.exceptions import PermissionDenied, ValidationError
from django.shortcuts import get_object_or_404
from rest_framework import serializers, status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from classrooms.models import GuardianStudentRelationship, StudentProfile
from rewards.models import StudentReward
from .models import Activity, CaseRelease, StudentCaseProgress
from .registry import activity_registry
from .services.execution import can_access_student, get_or_start_progress, submit_response


class StudentLoginAPI(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []

    def post(self, request):
        identifier = str(request.data.get("identifier", "")).casefold()
        profile = StudentProfile.objects.filter(access_identifier=identifier, simplified_access_enabled=True).first()
        user = authenticate(request, username=identifier, password=request.data.get("pin", ""))
        if not profile or not user or user.person_id != profile.person_id:
            return Response({"detail": "Credenciais inválidas."}, status=status.HTTP_400_BAD_REQUEST)
        login(request, user)
        return Response({"student_id": profile.pk, "name": profile.person.name})


def _student_for_user(user):
    return get_object_or_404(StudentProfile, person_id=user.person_id) if user.person_id else None


class ReleasedCasesAPI(APIView):
    def get(self, request):
        student = _student_for_user(request.user)
        if not student:
            raise PermissionDenied
        from classrooms.models import Enrollment
        classroom_ids = Enrollment.objects.filter(student=student, status=Enrollment.Status.ACTIVE).values("classroom_id")
        releases = CaseRelease.objects.filter(classroom_id__in=classroom_ids, status=CaseRelease.Status.ACTIVE).select_related("case_version__learning_case", "classroom")
        data = [{"id": r.pk, "case": {"code": r.case_version.learning_case.code, "title": r.case_version.learning_case.title, "summary": r.case_version.learning_case.summary}, "version": r.case_version.version_number, "classroom": r.classroom.name, "available_from": r.available_from, "available_until": r.available_until} for r in releases if r.is_available()]
        return Response(data)


class ExecutionAPI(APIView):
    def get(self, request, release_pk):
        student = _student_for_user(request.user)
        release = get_object_or_404(CaseRelease.objects.select_related("case_version__learning_case").prefetch_related("case_version__stages__activities__asset"), pk=release_pk)
        progress = get_or_start_progress(release, student)
        stages = [{"id": stage.pk, "title": stage.title, "order": stage.display_order, "activities": [activity_registry.get(a.activity_type).public_data(a) for a in stage.activities.all()]} for stage in release.case_version.stages.all()]
        return Response({"progress_id": progress.pk, "status": progress.status, "case": release.case_version.learning_case.title, "stages": stages})


class SubmitResponseAPI(APIView):
    def post(self, request, progress_pk, activity_pk):
        student = _student_for_user(request.user)
        progress = get_object_or_404(StudentCaseProgress, pk=progress_pk, student=student)
        activity = get_object_or_404(Activity, pk=activity_pk)
        try:
            attempt = submit_response(progress=progress, activity=activity, user=request.user, response=request.data.get("response", {}))
        except ValidationError as exc:
            return Response({"errors": exc.messages}, status=400)
        return Response({"result": attempt.result, "progress": {"status": attempt.activity_progress.progress.status, "percentage": attempt.activity_progress.progress.percentage}})


class ProgressAPI(APIView):
    def get(self, request, pk):
        progress = get_object_or_404(StudentCaseProgress.objects.select_related("student", "release__case_version__learning_case"), pk=pk)
        if not can_access_student(request.user, progress.student, guardian=True, leader=True):
            raise PermissionDenied
        return Response({"id": progress.pk, "student_id": progress.student_id, "case": progress.release.case_version.learning_case.title, "status": progress.status, "score": progress.score, "percentage": progress.percentage, "activities": list(progress.activity_progresses.values("activity_id", "completed", "best_score", "attempts_count"))})


class DossierAPI(APIView):
    def get(self, request, student_pk=None):
        student = get_object_or_404(StudentProfile, pk=student_pk) if student_pk else _student_for_user(request.user)
        if not student or not can_access_student(request.user, student, guardian=True, leader=True):
            raise PermissionDenied
        return Response({
            "student": {"id": student.pk, "name": student.person.name},
            "progress": list(student.case_progresses.values("id", "status", "percentage", "score")),
            "rewards": list(StudentReward.objects.filter(student=student).values("reward__name", "reward__reward_type", "granted_at")),
            "recommendations": list(student.recommendations.values("kind", "title", "message", "status", "metadata")),
        })


class FamilyAPI(APIView):
    def get(self, request):
        if not request.user.person_id:
            raise PermissionDenied
        ids = GuardianStudentRelationship.objects.filter(guardian_id=request.user.person_id, status=GuardianStudentRelationship.Status.ACTIVE).values("student_id")
        students = StudentProfile.objects.filter(person_id__in=ids).select_related("person")
        return Response([{"id": item.pk, "name": item.person.name, "progress": list(item.case_progresses.values("id", "status", "percentage"))} for item in students])

