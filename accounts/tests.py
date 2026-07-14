from django.contrib.auth.models import Group
from django.test import TestCase

from people.models import Person

from .models import User


class SuperuserMemberLeaderTests(TestCase):
    def test_new_superuser_becomes_member_and_leader(self):
        user = User.objects.create_superuser(
            username="pastor",
            email="pastor@example.com",
            password="test-password",
        )

        user.refresh_from_db()
        self.assertIsNotNone(user.person)
        self.assertEqual(user.person.name, "pastor")
        self.assertEqual(user.person.person_type, Person.Type.MEMBER)
        self.assertTrue(user.person.facial_recognition_consent)
        self.assertIsNotNone(user.person.consent_recorded_at)
        self.assertTrue(user.groups.filter(name="Leaders").exists())

    def test_regular_user_does_not_create_person(self):
        user = User.objects.create_user(
            username="voluntario",
            password="test-password",
        )

        self.assertIsNone(user.person)
        self.assertFalse(Group.objects.get(name="Leaders").user_set.filter(pk=user.pk).exists())
