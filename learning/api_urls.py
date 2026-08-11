from django.urls import path
from .api import DossierAPI, ExecutionAPI, FamilyAPI, ProgressAPI, ReleasedCasesAPI, StudentLoginAPI, SubmitResponseAPI

urlpatterns = [
    path("auth/student/", StudentLoginAPI.as_view(), name="acv_api_student_login"),
    path("releases/", ReleasedCasesAPI.as_view(), name="acv_api_releases"),
    path("releases/<int:release_pk>/execution/", ExecutionAPI.as_view(), name="acv_api_execution"),
    path("progress/<int:progress_pk>/activities/<int:activity_pk>/submit/", SubmitResponseAPI.as_view(), name="acv_api_submit"),
    path("progress/<int:pk>/", ProgressAPI.as_view(), name="acv_api_progress"),
    path("dossier/", DossierAPI.as_view(), name="acv_api_dossier"), path("dossier/<int:student_pk>/", DossierAPI.as_view(), name="acv_api_dossier_student"),
    path("family/", FamilyAPI.as_view(), name="acv_api_family"),
]
