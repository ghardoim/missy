from django import forms

from .models import Camera


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ["name", "is_active", "capture_interval_ms"]
        help_texts = {"capture_interval_ms": "Intervalo entre uploads em milissegundos (mínimo 250)."}

    def clean_capture_interval_ms(self):
        value = self.cleaned_data["capture_interval_ms"]
        if value < 250:
            raise forms.ValidationError("O intervalo mínimo é 250 ms.")
        return value
