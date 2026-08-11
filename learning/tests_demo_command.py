from io import StringIO

from django.core.management import call_command
from django.test import TestCase, override_settings

from classrooms.models import Enrollment, GuardianStudentRelationship, StudentProfile
from learning.models import Activity, CaseRelease, LearningCase


class CreateACVDemoCommandTests(TestCase):
    @override_settings(DEBUG=True)
    def test_command_creates_complete_idempotent_demo(self):
        output = StringIO()
        call_command("create_acv_demo", "--confirm", stdout=output)
        call_command("create_acv_demo", "--confirm", stdout=output)

        self.assertEqual(LearningCase.objects.filter(code="DEMO-ACV").count(), 1)
        self.assertGreaterEqual(Activity.objects.filter(stage__case_version__learning_case__code="DEMO-ACV").count(), 7)
        self.assertEqual(CaseRelease.objects.count(), 1)
        self.assertEqual(Enrollment.objects.count(), 1)
        self.assertEqual(GuardianStudentRelationship.objects.count(), 1)
        student = StudentProfile.objects.get(access_identifier="agente-demo")
        self.assertTrue(student.person.user_account.check_password("2468"))
