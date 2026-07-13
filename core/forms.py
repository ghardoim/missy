from django import forms

from .models import SystemSettings


class SystemSettingsForm(forms.ModelForm):
    class Meta:
        model = SystemSettings
        fields = ["church_name", "logo", "phone", "email", "address", "timezone", "default_absence_threshold_days", "appearance_deduplication_minutes", "recognition_tolerance"]
        widgets = {"address": forms.Textarea(attrs={"rows": 3})}
