from django import forms

from people.models import Person

from .models import Discipleship


class DiscipleshipForm(forms.ModelForm):
    class Meta:
        model = Discipleship
        fields = ["person", "discipler", "reason", "notes", "status", "due_at", "completed_at"]
        widgets = {
            "due_at": forms.DateTimeInput(attrs={"type": "datetime-local"}, format="%Y-%m-%dT%H:%M"),
            "completed_at": forms.DateTimeInput(attrs={"type": "datetime-local"}, format="%Y-%m-%dT%H:%M"),
            "notes": forms.Textarea(attrs={"rows": 4}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["person"].queryset = Person.objects.filter(is_active=True)
        self.fields["discipler"].queryset = Person.objects.filter(
            is_active=True,
            person_type=Person.Type.MEMBER,
        )
