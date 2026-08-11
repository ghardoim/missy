from django.contrib import admin
from .models import Activity, ActivityAttempt, ActivityProgress, Asset, AuditLog, CaseRelease, CaseStage, CaseVersion, CompetencyTag, FamilyMissionCompletion, LearningCase, ScriptureReference, StudentCaseProgress

admin.site.register([Asset, LearningCase, CaseVersion, CaseStage, Activity, CompetencyTag, ScriptureReference, CaseRelease, StudentCaseProgress, ActivityProgress, ActivityAttempt, FamilyMissionCompletion, AuditLog])
