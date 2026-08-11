from django import forms

from classrooms.models import Classroom
from rewards.models import Reward
from .models import Activity, Asset, CaseRelease, CaseStage, CaseVersion, LearningCase


class JSONWidget(forms.Textarea):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("attrs", {"rows": 5, "spellcheck": "false", "class": "code-input"})
        super().__init__(*args, **kwargs)


class LearningCaseForm(forms.ModelForm):
    class Meta:
        model = LearningCase
        fields = ["code", "title", "summary", "description", "cover_asset", "status"]
        labels = {
            "code": "Código administrativo",
            "title": "Título",
            "summary": "Resumo",
            "description": "Descrição",
            "cover_asset": "Arquivo de capa",
            "status": "Situação",
        }
        widgets = {"description": forms.Textarea(attrs={"rows": 5})}


class CaseVersionForm(forms.ModelForm):
    class Meta:
        model = CaseVersion
        fields = ["completion_config"]
        labels = {"completion_config": "Critérios de conclusão"}
        help_texts = {"completion_config": "Configuração JSON validada dos critérios de conclusão."}
        widgets = {"completion_config": JSONWidget()}


class CaseStageForm(forms.ModelForm):
    class Meta:
        model = CaseStage
        fields = ["title", "description", "display_order", "is_required", "unlock_configuration"]
        labels = {
            "title": "Título",
            "description": "Descrição",
            "display_order": "Ordem de exibição",
            "is_required": "Etapa obrigatória",
            "unlock_configuration": "Configuração de liberação",
        }
        help_texts = {"unlock_configuration": "Configuração JSON para liberação progressiva da etapa."}
        widgets = {"description": forms.Textarea(attrs={"rows": 3}), "unlock_configuration": JSONWidget()}


class ActivityForm(forms.ModelForm):
    class Meta:
        model = Activity
        fields = ["activity_type", "title", "instructions", "display_order", "is_required", "asset", "public_config", "evaluation_config", "completion_config", "attempt_limit", "competency_tags", "scripture_references"]
        labels = {
            "activity_type": "Tipo de atividade",
            "title": "Título",
            "instructions": "Instruções",
            "display_order": "Ordem de exibição",
            "is_required": "Atividade obrigatória",
            "asset": "Arquivo associado",
            "public_config": "Configuração pública",
            "evaluation_config": "Configuração privada de avaliação",
            "completion_config": "Configuração de conclusão",
            "attempt_limit": "Limite de tentativas",
            "competency_tags": "Competências",
            "scripture_references": "Referências bíblicas",
        }
        help_texts = {
            "public_config": "JSON enviado ao navegador do aluno. Não inclua respostas corretas.",
            "evaluation_config": "JSON privado utilizado somente pelo servidor para avaliar respostas.",
            "completion_config": "JSON opcional com regras específicas de conclusão.",
        }
        widgets = {
            "instructions": forms.Textarea(attrs={"rows": 4}),
            "public_config": JSONWidget(), "evaluation_config": JSONWidget(), "completion_config": JSONWidget(),
            "competency_tags": forms.SelectMultiple(attrs={"size": 6}), "scripture_references": forms.SelectMultiple(attrs={"size": 6}),
        }


class ReleaseForm(forms.ModelForm):
    class Meta:
        model = CaseRelease
        fields = ["case_version", "classroom", "available_from", "available_until"]
        labels = {
            "case_version": "Versão publicada do Caso",
            "classroom": "Turma",
            "available_from": "Disponível a partir de",
            "available_until": "Disponível até",
        }
        widgets = {"available_from": forms.DateTimeInput(attrs={"type": "datetime-local"}), "available_until": forms.DateTimeInput(attrs={"type": "datetime-local"})}

    def __init__(self, *args, user=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["case_version"].queryset = CaseVersion.objects.filter(status=CaseVersion.Status.PUBLISHED).select_related("learning_case")
        if user and not (user.is_superuser or user.has_perm("learning.release_caseversion")):
            self.fields["classroom"].queryset = Classroom.objects.filter(leaders=user, status=Classroom.Status.ACTIVE)


class AssetForm(forms.ModelForm):
    class Meta:
        model = Asset
        fields = ["file"]
        labels = {"file": "Arquivo"}

    def save(self, commit=True, *, actor=None):
        asset = super().save(commit=False)
        upload = self.cleaned_data["file"]
        asset.original_filename = upload.name
        asset.mime_type = upload.content_type or "application/octet-stream"
        asset.size = upload.size
        asset.created_by = actor
        asset.full_clean()
        if commit:
            asset.save()
        return asset


class RewardLinkForm(forms.Form):
    rewards = forms.ModelMultipleChoiceField(
        queryset=Reward.objects.filter(is_active=True),
        required=False,
        label="Recompensas associadas",
    )
