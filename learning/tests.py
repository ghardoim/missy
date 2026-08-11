from datetime import timedelta

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.exceptions import PermissionDenied, ValidationError
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from classrooms.models import Classroom, Enrollment, GuardianStudentRelationship, StudentProfile
from notifications.models import Notification
from orion.models import Recommendation
from people.models import Person
from rewards.models import CaseVersionReward, Reward, StudentReward
from .models import Activity, ActivityAttempt, CaseRelease, CaseStage, CaseVersion, LearningCase
from .forms import ActivityForm, CaseStageForm, LearningCaseForm, ReleaseForm
from .registry import activity_registry
from .services.content import clone_version, publish_version
from .services.execution import get_or_start_progress, submit_response
from .services.releases import release_case


class ACVFixture(TestCase):
    def setUp(self):
        self.admin = get_user_model().objects.create_superuser(username="admin-acv", password="password")
        student_person = Person.objects.create(name="Aluno", person_type=Person.Type.VISITOR)
        self.student = StudentProfile.objects.create(person=student_person, access_identifier="aluno")
        self.student_user = get_user_model().objects.create_user(username="aluno", password="1234", person=student_person)
        self.student_user.groups.add(Group.objects.get(name="Students"))
        leader_person = Person.objects.create(name="Líder", person_type=Person.Type.MEMBER)
        self.leader = get_user_model().objects.create_user(username="lider", password="password", person=leader_person)
        self.leader.groups.add(Group.objects.get(name="Leaders"))
        self.classroom = Classroom.objects.create(name="Turma Alfa")
        self.classroom.leaders.add(self.leader)
        Enrollment.objects.create(classroom=self.classroom, student=self.student)

    def build_case(self, *, attempt_limit=3):
        case = LearningCase.objects.create(code="GEN-1", title="Caso genérico", created_by=self.admin)
        version = CaseVersion.objects.create(learning_case=case, version_number=1, completion_config={"type": "ALL_REQUIRED"}, created_by=self.admin)
        stage = CaseStage.objects.create(case_version=version, title="Etapa", display_order=1)
        activity = Activity.objects.create(
            stage=stage, activity_type=Activity.Type.SINGLE_CHOICE, title="Pergunta", display_order=1,
            public_config={"choices": [{"id": "a", "text": "Alternativa A"}, {"id": "b", "text": "Alternativa B"}]},
            evaluation_config={"correct_option_ids": ["b"]}, attempt_limit=attempt_limit,
        )
        return case, version, stage, activity


class EmptyStateAndPermissionsTests(ACVFixture):
    def test_database_starts_without_cases_and_cms_has_empty_state(self):
        self.client.force_login(self.admin)
        response = self.client.get(reverse("case_list"))
        self.assertEqual(LearningCase.objects.count(), 0)
        self.assertContains(response, "Nenhum Caso cadastrado")

    def test_student_cannot_access_unreleased_case_or_another_dossier(self):
        other_person = Person.objects.create(name="Outro", person_type=Person.Type.VISITOR)
        other = StudentProfile.objects.create(person=other_person, access_identifier="outro")
        self.client.force_login(self.student_user)
        self.assertEqual(self.client.get(reverse("student_dossier_for", args=[other.pk])).status_code, 403)

    def test_leader_group_does_not_receive_publish_permission(self):
        self.assertFalse(self.leader.has_perm("learning.publish_caseversion"))

    def test_unlinked_guardian_cannot_read_dossier(self):
        guardian_person = Person.objects.create(name="Responsável", person_type=Person.Type.MEMBER)
        guardian = get_user_model().objects.create_user(username="resp", password="password", person=guardian_person)
        self.client.force_login(guardian)
        self.assertEqual(self.client.get(reverse("student_dossier_for", args=[self.student.pk])).status_code, 403)


class ContentLifecycleTests(ACVFixture):
    def test_invalid_version_cannot_publish(self):
        case = LearningCase.objects.create(code="EMPTY", title="Vazio", created_by=self.admin)
        version = CaseVersion.objects.create(learning_case=case, version_number=1, created_by=self.admin)
        with self.assertRaises(ValidationError):
            publish_version(version, self.admin)

    def test_publish_freezes_and_clone_deep_copies_content(self):
        _, version, stage, activity = self.build_case()
        publish_version(version, self.admin)
        activity.title = "Alterada"
        with self.assertRaises(ValidationError):
            activity.save()
        clone = clone_version(version, self.admin)
        self.assertEqual(clone.status, CaseVersion.Status.DRAFT)
        self.assertNotEqual(clone.stages.first().pk, stage.pk)
        self.assertNotEqual(clone.stages.first().activities.first().pk, activity.pk)

    def test_public_serialization_never_contains_correct_answer(self):
        _, _, _, activity = self.build_case()
        payload = activity_registry.get(activity.activity_type).public_data(activity)
        self.assertNotIn("evaluation_config", payload)
        self.assertNotIn("correct_option_ids", str(payload))

    def test_only_published_version_can_be_released(self):
        _, version, _, _ = self.build_case()
        with self.assertRaises(ValidationError):
            release_case(version=version, classroom=self.classroom, actor=self.leader, available_from=timezone.now())


class FullFlowTests(ACVFixture):
    def test_end_to_end_evaluation_orion_reward_and_family_access(self):
        _, version, _, activity = self.build_case()
        reference = activity.scripture_references.create(reference="Referência de teste")
        reward = Reward.objects.create(name="Medalha teste", reward_type=Reward.Type.MEDAL)
        CaseVersionReward.objects.create(case_version=version, reward=reward)
        publish_version(version, self.admin)
        release = release_case(version=version, classroom=self.classroom, actor=self.leader, available_from=timezone.now())
        progress = get_or_start_progress(release, self.student)

        first = submit_response(progress=progress, activity=activity, user=self.student_user, response={"option_ids": ["a"]})
        second = submit_response(progress=progress, activity=activity, user=self.student_user, response={"option_ids": ["a"]})
        self.assertFalse(first.result["passed"])
        self.assertEqual(first.result["score"], 0)
        self.assertTrue(Recommendation.objects.filter(student=self.student, kind=Recommendation.Kind.REPEATED_REFERENCE).exists())

        third = submit_response(progress=progress, activity=activity, user=self.student_user, response={"option_ids": ["b"], "score": 9999})
        progress.refresh_from_db()
        self.assertTrue(third.result["passed"])
        self.assertEqual(third.result["score"], 100)
        self.assertEqual(progress.status, progress.Status.COMPLETED)
        self.assertEqual(StudentReward.objects.filter(student=self.student, reward=reward).count(), 1)
        self.assertTrue(Notification.objects.filter(recipient=self.student_user, notification_type=Notification.Type.REWARD_GRANTED).exists())

        with self.assertRaises(ValidationError):
            submit_response(progress=progress, activity=activity, user=self.student_user, response={"option_ids": ["b"]})
        self.assertEqual(StudentReward.objects.filter(student=self.student, reward=reward).count(), 1)

        guardian_person = Person.objects.create(name="Responsável", person_type=Person.Type.MEMBER)
        guardian = get_user_model().objects.create_user(username="guardian", password="password", person=guardian_person)
        GuardianStudentRelationship.objects.create(guardian=guardian_person, student=self.student.person)
        self.client.force_login(guardian)
        self.assertEqual(self.client.get(reverse("student_dossier_for", args=[self.student.pk])).status_code, 200)

    def test_expired_release_is_not_available(self):
        _, version, _, _ = self.build_case()
        publish_version(version, self.admin)
        release = CaseRelease.objects.create(case_version=version, classroom=self.classroom, released_by=self.leader, available_from=timezone.now() - timedelta(days=2), available_until=timezone.now() - timedelta(days=1))
        with self.assertRaises(PermissionDenied):
            get_or_start_progress(release, self.student)


class EvaluationStrategiesTests(TestCase):
    def test_normalized_text_and_set_match(self):
        handler = activity_registry.get(Activity.Type.TEXT_INPUT)
        result = handler.evaluate({"text": "  RESPOSTA   certa "}, {"strategy": "NORMALIZED_TEXT", "accepted_answers": ["resposta certa"]})
        self.assertTrue(result["passed"])
        result = handler.evaluate({"text": "dois, um"}, {"strategy": "SET_MATCH", "accepted_answers": ["um", "dois"]})
        self.assertTrue(result["passed"])

    def test_cms_forms_have_portuguese_labels(self):
        self.assertEqual(LearningCaseForm().fields["cover_asset"].label, "Arquivo de capa")
        self.assertEqual(CaseStageForm().fields["display_order"].label, "Ordem de exibição")
        self.assertEqual(ActivityForm().fields["evaluation_config"].label, "Configuração privada de avaliação")
        self.assertEqual(ReleaseForm().fields["available_until"].label, "Disponível até")
