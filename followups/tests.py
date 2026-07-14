from django.core.exceptions import ValidationError
from django.test import TestCase

from people.models import Person

from .forms import DiscipleshipForm
from .models import Discipleship


class DiscipleshipRulesTests(TestCase):
    def setUp(self):
        self.member = Person.objects.create(name="Líder", person_type=Person.Type.MEMBER)
        self.other_member = Person.objects.create(name="Membro", person_type=Person.Type.MEMBER)
        self.visitor = Person.objects.create(name="Visitante", person_type=Person.Type.VISITOR)

    def test_visitor_can_be_discipled_by_member(self):
        discipleship = Discipleship.objects.create(
            person=self.visitor,
            discipler=self.member,
            reason="Primeira visita",
        )

        self.assertEqual(discipleship.discipler, self.member)

    def test_member_can_be_discipled_by_another_member(self):
        discipleship = Discipleship.objects.create(
            person=self.other_member,
            discipler=self.member,
            reason="Integração",
        )

        self.assertEqual(discipleship.person, self.other_member)

    def test_visitor_cannot_be_discipler(self):
        with self.assertRaises(ValidationError):
            Discipleship.objects.create(
                person=self.member,
                discipler=self.visitor,
                reason="Inválido",
            )

    def test_person_cannot_disciple_themselves(self):
        with self.assertRaises(ValidationError):
            Discipleship.objects.create(
                person=self.member,
                discipler=self.member,
                reason="Inválido",
            )

    def test_form_lists_only_active_members_as_disciplers(self):
        form = DiscipleshipForm()

        self.assertQuerySetEqual(
            form.fields["discipler"].queryset,
            Person.objects.filter(
                is_active=True,
                person_type=Person.Type.MEMBER,
            ),
            ordered=False,
        )
