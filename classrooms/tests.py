from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.test import TestCase

from people.models import Person
from .forms import ClassroomForm, EnrollmentForm, GuardianRelationshipForm, StudentCreateForm
from .models import GuardianStudentRelationship, StudentProfile


class StudentIdentityTests(TestCase):
    def test_student_reuses_person_and_pin_uses_django_hash(self):
        form = StudentCreateForm({"name": "Agente", "access_identifier": "agente-7", "pin": "4826"})
        self.assertTrue(form.is_valid(), form.errors)
        profile = form.save()
        user = get_user_model().objects.get(person=profile.person)
        self.assertEqual(Person.objects.count(), 1)
        self.assertNotEqual(user.password, "4826")
        self.assertTrue(user.check_password("4826"))
        self.assertTrue(user.groups.filter(name="Students").exists())
        self.assertFalse(profile.person.facial_recognition_consent)

    def test_guardian_relationship_requires_student_profile(self):
        guardian = Person.objects.create(name="Responsável", person_type=Person.Type.MEMBER)
        person = Person.objects.create(name="Pessoa", person_type=Person.Type.VISITOR)
        with self.assertRaises(ValidationError):
            GuardianStudentRelationship.objects.create(guardian=guardian, student=person)

    def test_acv_classroom_forms_have_portuguese_labels(self):
        self.assertEqual(ClassroomForm().fields["leaders"].label, "Líderes")
        self.assertEqual(EnrollmentForm().fields["student"].label, "Aluno")
        self.assertEqual(GuardianRelationshipForm().fields["relationship_type"].label, "Tipo de vínculo")
