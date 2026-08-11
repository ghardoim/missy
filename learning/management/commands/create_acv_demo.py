from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from classrooms.models import Classroom, Enrollment, GuardianStudentRelationship, StudentProfile
from learning.models import Activity, CaseRelease, CaseStage, CaseVersion, CompetencyTag, LearningCase, ScriptureReference
from learning.services.content import publish_version
from learning.services.releases import release_case
from people.models import Person
from rewards.models import CaseVersionReward, Reward


class Command(BaseCommand):
    help = "Cria dados inteiramente fictícios para testar manualmente o ACV. Nunca é executado automaticamente."

    def add_arguments(self, parser):
        parser.add_argument("--confirm", action="store_true", help="Confirma a criação dos dados fictícios.")
        parser.add_argument("--allow-production", action="store_true", help="Permite execução consciente com DEBUG=False.")

    @transaction.atomic
    def handle(self, *args, **options):
        if not options["confirm"]:
            raise CommandError("Use --confirm para declarar que deseja criar dados fictícios.")
        if not settings.DEBUG and not options["allow_production"]:
            raise CommandError("Comando de demonstração bloqueado com DEBUG=False. Use --allow-production conscientemente.")

        leader = self._user("lider-demo", "Líder de Demonstração", "demo-lider-2026", Person.Type.MEMBER, "Leaders")
        guardian = self._user("responsavel-demo", "Responsável de Demonstração", "demo-responsavel-2026", Person.Type.MEMBER, "Guardians")
        student_user = self._user("agente-demo", "Agente de Demonstração", "2468", Person.Type.VISITOR, "Students")
        student, _ = StudentProfile.objects.get_or_create(
            person=student_user.person,
            defaults={"access_identifier": "agente-demo"},
        )
        if student.access_identifier != "agente-demo":
            student.access_identifier = "agente-demo"
            student.save(update_fields=["access_identifier", "updated_at"])

        relationship, _ = GuardianStudentRelationship.objects.get_or_create(
            guardian=guardian.person,
            student=student.person,
            defaults={"relationship_type": "Responsável de demonstração"},
        )
        classroom, _ = Classroom.objects.get_or_create(
            name="Turma de Demonstração ACV",
            defaults={"description": "Turma fictícia criada exclusivamente para testes manuais."},
        )
        classroom.leaders.add(leader)
        Enrollment.objects.update_or_create(
            classroom=classroom,
            student=student,
            defaults={"status": Enrollment.Status.ACTIVE, "ended_at": None},
        )

        learning_case, created = LearningCase.objects.get_or_create(
            code="DEMO-ACV",
            defaults={
                "title": "Operação Farol — demonstração",
                "summary": "Caso inteiramente fictício para experimentar atividades do ACV.",
                "description": "Conteúdo sem finalidade oficial, criado somente para validação manual da plataforma.",
                "created_by": leader,
            },
        )
        version = learning_case.versions.filter(status=CaseVersion.Status.PUBLISHED).order_by("-version_number").first()
        if version is None:
            version = self._create_content(learning_case, leader)

        release = CaseRelease.objects.filter(case_version=version, classroom=classroom).first()
        if release is None:
            release = release_case(
                version=version,
                classroom=classroom,
                actor=leader,
                available_from=timezone.now(),
            )

        self.stdout.write(self.style.SUCCESS("Demonstração ACV pronta."))
        self.stdout.write(f"Caso: {learning_case.title} ({learning_case.code})")
        self.stdout.write(f"Turma: {classroom.name} | liberação #{release.pk}")
        self.stdout.write("Aluno: agente-demo | PIN: 2468")
        self.stdout.write("Líder: lider-demo | senha: demo-lider-2026")
        self.stdout.write("Responsável: responsavel-demo | senha: demo-responsavel-2026")
        self.stdout.write("Acesse /acv/login-aluno/ para testar como aluno.")

    def _user(self, username, name, password, person_type, group_name):
        User = get_user_model()
        user = User.objects.filter(username=username).select_related("person").first()
        if user is None:
            person = Person.objects.create(name=name, person_type=person_type)
            user = User.objects.create_user(username=username, person=person)
        elif user.person is None:
            user.person = Person.objects.create(name=name, person_type=person_type)
            user.save(update_fields=["person"])
        user.set_password(password)
        user.is_active = True
        user.save(update_fields=["password", "is_active"])
        group, _ = Group.objects.get_or_create(name=group_name)
        user.groups.add(group)
        return user

    def _create_content(self, learning_case, creator):
        version_number = (learning_case.versions.order_by("-version_number").values_list("version_number", flat=True).first() or 0) + 1
        version = CaseVersion.objects.create(
            learning_case=learning_case,
            version_number=version_number,
            completion_config={"type": "ALL_REQUIRED"},
            created_by=creator,
        )
        briefing = CaseStage.objects.create(
            case_version=version,
            title="Receber o briefing",
            description="Conheça a missão e observe as evidências.",
            display_order=1,
        )
        investigation = CaseStage.objects.create(
            case_version=version,
            title="Investigar as pistas",
            description="Responda aos desafios usando somente as informações apresentadas.",
            display_order=2,
        )
        conclusion = CaseStage.objects.create(
            case_version=version,
            title="Concluir a missão",
            description="Converse em família e entregue seu relatório.",
            display_order=3,
        )
        competency, _ = CompetencyTag.objects.get_or_create(code="analise-de-fontes", defaults={"name": "Análise de fontes"})
        reference, _ = ScriptureReference.objects.get_or_create(reference="Provérbios 18:13")

        Activity.objects.create(
            stage=briefing, activity_type=Activity.Type.BRIEFING, title="Mensagem da central",
            instructions="Leia o briefing antes de avançar.", display_order=1,
            public_config={"body": "Um relatório chegou à agência com informações conflitantes. Sua missão é observar, comparar e verificar antes de concluir."},
        )
        single = Activity.objects.create(
            stage=investigation, activity_type=Activity.Type.SINGLE_CHOICE, title="Escolha a primeira ação",
            instructions="Qual atitude demonstra uma investigação cuidadosa?", display_order=1, attempt_limit=3,
            public_config={"choices": [
                {"id": "a", "text": "Compartilhar imediatamente"},
                {"id": "b", "text": "Verificar a fonte e comparar evidências"},
                {"id": "c", "text": "Escolher a versão mais popular"},
            ]},
            evaluation_config={"correct_option_ids": ["b"]},
        )
        single.competency_tags.add(competency)
        single.scripture_references.add(reference)
        multiple = Activity.objects.create(
            stage=investigation, activity_type=Activity.Type.MULTIPLE_CHOICE, title="Selecione evidências confiáveis",
            instructions="Marque as duas opções que ajudam a confirmar uma informação.", display_order=2, attempt_limit=3,
            public_config={"choices": [
                {"id": "source", "text": "Fonte identificada"},
                {"id": "context", "text": "Contexto completo"},
                {"id": "rumor", "text": "Rumor sem autoria"},
            ]},
            evaluation_config={"correct_option_ids": ["source", "context"]},
        )
        multiple.competency_tags.add(competency)
        Activity.objects.create(
            stage=investigation, activity_type=Activity.Type.TEXT_INPUT, title="Registre o procedimento",
            instructions="Digite: verificar a fonte", display_order=3, attempt_limit=3,
            public_config={"placeholder": "Sua resposta"},
            evaluation_config={"strategy": "NORMALIZED_TEXT", "accepted_answers": ["verificar a fonte"]},
        )
        Activity.objects.create(
            stage=investigation, activity_type=Activity.Type.CIPHER_CHALLENGE, title="Decifre a palavra-chave",
            instructions="A palavra-chave é formada pelas letras VER-DA-DE. Digite a palavra completa.", display_order=4, attempt_limit=3,
            public_config={"hint": "Una as três partes."},
            evaluation_config={"strategy": "NORMALIZED_TEXT", "accepted_answers": ["verdade"]},
        )
        Activity.objects.create(
            stage=conclusion, activity_type=Activity.Type.FAMILY_MISSION, title="Conversa de investigadores",
            instructions="Converse com um responsável sobre como verificar informações antes de compartilhá-las.", display_order=1,
            public_config={"completion_role": "ANY_ALLOWED", "body": "Registrem juntos uma ação prática para esta semana."},
        )
        Activity.objects.create(
            stage=conclusion, activity_type=Activity.Type.FINAL_REPORT, title="Relatório final",
            instructions="Escreva brevemente o que você aprendeu nesta missão.", display_order=2,
            public_config={"placeholder": "Meu relatório"},
            evaluation_config={"strategy": "NON_AUTOMATIC"},
        )

        reward, _ = Reward.objects.get_or_create(
            name="Medalha Farol — demonstração",
            defaults={"description": "Recompensa fictícia para testar o dossiê.", "reward_type": Reward.Type.MEDAL},
        )
        CaseVersionReward.objects.get_or_create(case_version=version, reward=reward)
        return publish_version(version, creator)
