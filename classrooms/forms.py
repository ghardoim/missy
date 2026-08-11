from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.db import transaction

from people.models import Person
from .models import Classroom, Enrollment, GuardianStudentRelationship, StudentProfile


class StudentCreateForm(forms.Form):
    name = forms.CharField(max_length=200, label="Nome")
    access_identifier = forms.SlugField(max_length=80, label="Identificador de acesso")
    pin = forms.CharField(min_length=4, max_length=128, widget=forms.PasswordInput, label="PIN ou senha simplificada")

    def clean_access_identifier(self):
        value = self.cleaned_data["access_identifier"].casefold()
        if StudentProfile.objects.filter(access_identifier=value).exists() or get_user_model().objects.filter(username=value).exists():
            raise forms.ValidationError("Identificador já utilizado.")
        return value

    @transaction.atomic
    def save(self):
        person = Person.objects.create(name=self.cleaned_data["name"], person_type=Person.Type.VISITOR)
        profile = StudentProfile.objects.create(person=person, access_identifier=self.cleaned_data["access_identifier"])
        user = get_user_model().objects.create_user(username=profile.access_identifier, password=self.cleaned_data["pin"], person=person)
        group, _ = Group.objects.get_or_create(name="Students")
        user.groups.add(group)
        return profile


class StudentAccessForm(forms.Form):
    access_identifier = forms.CharField(label="Identificador")
    pin = forms.CharField(widget=forms.PasswordInput, label="PIN ou senha")


class GuardianRelationshipForm(forms.ModelForm):
    class Meta:
        model = GuardianStudentRelationship
        fields = ["guardian", "student", "relationship_type", "status"]
        labels = {
            "guardian": "Responsável",
            "student": "Aluno",
            "relationship_type": "Tipo de vínculo",
            "status": "Situação",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["student"].queryset = Person.objects.filter(student_profile__isnull=False, is_active=True)
        self.fields["guardian"].queryset = Person.objects.filter(user_account__isnull=False, is_active=True)


class ClassroomForm(forms.ModelForm):
    class Meta:
        model = Classroom
        fields = ["name", "description", "leaders", "status"]
        labels = {
            "name": "Nome",
            "description": "Descrição",
            "leaders": "Líderes",
            "status": "Situação",
        }
        widgets = {"description": forms.Textarea(attrs={"rows": 3}), "leaders": forms.SelectMultiple(attrs={"size": 8})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["leaders"].queryset = get_user_model().objects.filter(groups__name="Leaders", is_active=True).distinct()


class EnrollmentForm(forms.ModelForm):
    class Meta:
        model = Enrollment
        fields = ["student", "status"]
        labels = {"student": "Aluno", "status": "Situação da matrícula"}

    def __init__(self, *args, classroom=None, **kwargs):
        super().__init__(*args, **kwargs)
        existing = classroom.enrollments.values("student_id") if classroom else []
        self.fields["student"].queryset = StudentProfile.objects.exclude(pk__in=existing).select_related("person")
