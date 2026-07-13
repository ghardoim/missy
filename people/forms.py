from django import forms
from django.utils import timezone

from .models import Ministry, Person, SmallGroup


class PersonForm(forms.ModelForm):
    class Meta:
        model = Person
        fields = ["name", "person_type", "phone", "email", "birth_date", "address", "notes", "is_active"]
        widgets = {"birth_date": forms.DateInput(attrs={"type": "date"}), "address": forms.Textarea(attrs={"rows": 2}), "notes": forms.Textarea(attrs={"rows": 3})}

    def save(self, commit=True):
        person = super().save(commit=False)
        if person.person_type == Person.Type.MEMBER:
            if not person.facial_recognition_consent:
                person.consent_recorded_at = timezone.now()
            person.facial_recognition_consent = True
        else:
            person.facial_recognition_consent = False
            person.consent_recorded_at = None
        if commit:
            person.save()
            self.save_m2m()
        return person


class FaceReferenceUploadForm(forms.Form):
    image = forms.ImageField(label="Foto facial")

    def clean_image(self):
        from django.conf import settings

        image = self.cleaned_data["image"]
        if image.size > settings.MAX_FACE_REFERENCE_BYTES:
            raise forms.ValidationError("A imagem excede o limite permitido.")
        if image.content_type not in {"image/jpeg", "image/png"}:
            raise forms.ValidationError("Envie uma imagem JPEG ou PNG.")
        return image


class MinistryForm(forms.ModelForm):
    class Meta:
        model = Ministry
        fields = ["name", "description", "leaders", "members", "is_active"]
        widgets = {
            "description": forms.Textarea(attrs={"rows": 3}),
            "leaders": forms.SelectMultiple(attrs={"size": 8}),
            "members": forms.SelectMultiple(attrs={"size": 12}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        members = Person.objects.filter(is_active=True, person_type=Person.Type.MEMBER)
        self.fields["leaders"].queryset = members
        self.fields["members"].queryset = members

    def clean_leaders(self):
        leaders = self.cleaned_data["leaders"]
        if not leaders:
            raise forms.ValidationError("Selecione pelo menos um líder.")
        return leaders


class SmallGroupForm(forms.ModelForm):
    class Meta:
        model = SmallGroup
        fields = ["name", "description", "leaders", "participants", "is_active"]
        widgets = {
            "description": forms.Textarea(attrs={"rows": 3}),
            "leaders": forms.SelectMultiple(attrs={"size": 8}),
            "participants": forms.SelectMultiple(attrs={"size": 12}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        active_people = Person.objects.filter(is_active=True)
        self.fields["leaders"].queryset = active_people.filter(person_type=Person.Type.MEMBER)
        self.fields["participants"].queryset = active_people

    def clean_leaders(self):
        leaders = self.cleaned_data["leaders"]
        if not leaders:
            raise forms.ValidationError("Selecione pelo menos um líder.")
        return leaders
