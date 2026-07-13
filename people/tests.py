from django.core.exceptions import ValidationError
from django.test import TestCase

from .forms import MinistryForm, PersonForm, SmallGroupForm
from .models import Ministry, Person, SmallGroup


class PersonTypeConsentTests(TestCase):
    def test_changing_visitor_to_member_records_consent(self):
        person = Person.objects.create(
            name="Visitante-1",
            person_type=Person.Type.VISITOR,
            facial_recognition_consent=False,
        )
        form = PersonForm(data={
            "name": "Gabriel",
            "person_type": Person.Type.MEMBER,
            "phone": "",
            "email": "",
            "birth_date": "",
            "address": "",
            "notes": "",
            "is_active": "on",
        }, instance=person)
        self.assertTrue(form.is_valid(), form.errors)
        updated = form.save()
        self.assertEqual(updated.person_type, Person.Type.MEMBER)
        self.assertTrue(updated.facial_recognition_consent)
        self.assertIsNotNone(updated.consent_recorded_at)

    def test_visitor_has_no_automatic_consent(self):
        form = PersonForm(data={
            "name": "Visitante",
            "person_type": Person.Type.VISITOR,
            "is_active": "on",
        })
        self.assertTrue(form.is_valid(), form.errors)
        visitor = form.save()
        self.assertFalse(visitor.facial_recognition_consent)
        self.assertIsNone(visitor.consent_recorded_at)


class CommunityRulesTests(TestCase):
    def setUp(self):
        self.member = Person.objects.create(name="Membro", person_type=Person.Type.MEMBER)
        self.visitor = Person.objects.create(name="Visitante", person_type=Person.Type.VISITOR)

    def test_ministry_requires_at_least_one_leader(self):
        form = MinistryForm(data={
            "name": "Louvor",
            "description": "",
            "leaders": [],
            "members": [self.member.pk],
            "is_active": "on",
        })

        self.assertFalse(form.is_valid())
        self.assertIn("leaders", form.errors)

    def test_ministry_rejects_visitor_as_member(self):
        ministry = Ministry.objects.create(name="Recepção")
        ministry.leaders.add(self.member)

        with self.assertRaises(ValidationError):
            ministry.members.add(self.visitor)

    def test_small_group_accepts_members_and_visitors(self):
        small_group = SmallGroup.objects.create(name="PG Centro")
        small_group.leaders.add(self.member)
        small_group.participants.add(self.member, self.visitor)

        self.assertCountEqual(
            small_group.participants.values_list("pk", flat=True),
            [self.member.pk, self.visitor.pk],
        )

    def test_small_group_rejects_visitor_as_leader(self):
        small_group = SmallGroup.objects.create(name="PG Norte")

        with self.assertRaises(ValidationError):
            small_group.leaders.add(self.visitor)

    def test_small_group_form_requires_at_least_one_leader(self):
        form = SmallGroupForm(data={
            "name": "PG Sul",
            "description": "",
            "leaders": [],
            "participants": [self.visitor.pk],
            "is_active": "on",
        })

        self.assertFalse(form.is_valid())
        self.assertIn("leaders", form.errors)
