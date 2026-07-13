from pathlib import Path

from django.core.files import File
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from people.models import Person
from recognition.services.encoding import FaceEncodingError, create_face_reference


class Command(BaseCommand):
    help = "Importa imagens do protótipo antigo como pessoas e referências faciais."

    def add_arguments(self, parser) -> None:
        parser.add_argument("--path", required=True, help="Diretório com imagens JPEG ou PNG.")
        parser.add_argument("--assume-consent", action="store_true", help="Confirma que já existe consentimento facial válido para todas as pessoas importadas.")

    def handle(self, *args, **options) -> None:
        directory = Path(options["path"])
        if not directory.is_dir():
            raise CommandError(f"Diretório não encontrado: {directory}")
        assume_consent = options["assume_consent"]
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            person, created = Person.objects.get_or_create(
                name=path.stem,
                defaults={"person_type": Person.Type.MEMBER},
            )
            if created:
                self.stdout.write(f"Pessoa criada: {person.name}")
            if not assume_consent:
                self.stdout.write(self.style.WARNING(f"Ignorada referência de {path.name}: use --assume-consent somente se houver consentimento válido."))
                continue
            if not person.facial_recognition_consent:
                person.facial_recognition_consent = True
                person.consent_recorded_at = timezone.now()
                person.save(update_fields=["facial_recognition_consent", "consent_recorded_at", "updated_at"])
            try:
                with path.open("rb") as source:
                    create_face_reference(person=person, uploaded_file=File(source, name=path.name))
                self.stdout.write(self.style.SUCCESS(f"Importada: {path.name}"))
            except FaceEncodingError as exc:
                self.stderr.write(self.style.WARNING(f"Rejeitada {path.name}: {'; '.join(exc.messages)}"))
            except OSError as exc:
                self.stderr.write(self.style.ERROR(f"Erro lendo {path.name}: {exc}"))
