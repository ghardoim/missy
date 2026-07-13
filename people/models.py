from django.db import models
from django.db.models import OuterRef, Subquery
from django.utils import timezone


class PersonQuerySet(models.QuerySet):
    def with_last_seen(self):
        from appearances.models import Appearance

        latest = Appearance.objects.filter(person=OuterRef("pk")).order_by("-detected_at").values("detected_at")[:1]
        return self.annotate(last_seen_at=Subquery(latest))


class Person(models.Model):
    class Type(models.TextChoices):
        MEMBER = "MEMBER", "Membro"
        VISITOR = "VISITOR", "Visitante"

    name = models.CharField("nome", max_length=200, db_index=True)
    person_type = models.CharField("tipo", max_length=10, choices=Type.choices)
    phone = models.CharField("telefone", max_length=30, blank=True)
    email = models.EmailField("e-mail", blank=True)
    birth_date = models.DateField("data de nascimento", blank=True, null=True)
    address = models.TextField("endereço", blank=True)
    notes = models.TextField("observações", blank=True)
    is_active = models.BooleanField("ativo", default=True)
    facial_recognition_consent = models.BooleanField("consentimento facial", default=False)
    consent_recorded_at = models.DateTimeField("consentimento registrado em", blank=True, null=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    objects = PersonQuerySet.as_manager()

    class Meta:
        ordering = ["name"]
        verbose_name = "pessoa"
        verbose_name_plural = "pessoas"
        permissions = [("deactivate_person", "Pode desativar pessoa")]

    @property
    def last_seen(self):
        if hasattr(self, "last_seen_at"):
            return self.last_seen_at
        latest = self.appearances.order_by("-detected_at").only("detected_at").first()
        return latest.detected_at if latest else None

    def save(self, *args, **kwargs) -> None:
        if self.person_type == self.Type.MEMBER:
            self.facial_recognition_consent = True
            self.consent_recorded_at = self.consent_recorded_at or timezone.now()
        else:
            self.facial_recognition_consent = False
            self.consent_recorded_at = None
        update_fields = kwargs.get("update_fields")
        if update_fields is not None:
            kwargs["update_fields"] = set(update_fields) | {"facial_recognition_consent", "consent_recorded_at"}
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return self.name


class FaceReference(models.Model):
    person = models.ForeignKey(Person, verbose_name="pessoa", on_delete=models.CASCADE, related_name="face_references")
    image = models.ImageField("imagem", upload_to="face_references/%Y/%m/")
    encoding = models.JSONField("codificação facial")
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        verbose_name = "referência facial"
        verbose_name_plural = "referências faciais"

    def __str__(self) -> str:
        return f"Referência facial de {self.person}"


class Ministry(models.Model):
    name = models.CharField("nome", max_length=150, unique=True)
    description = models.TextField("descrição", blank=True)
    leaders = models.ManyToManyField(
        Person,
        verbose_name="líderes",
        related_name="led_ministries",
        limit_choices_to={"person_type": Person.Type.MEMBER, "is_active": True},
    )
    members = models.ManyToManyField(
        Person,
        verbose_name="membros",
        related_name="ministries",
        blank=True,
        limit_choices_to={"person_type": Person.Type.MEMBER, "is_active": True},
    )
    is_active = models.BooleanField("ativo", default=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "ministério"
        verbose_name_plural = "ministérios"

    def __str__(self) -> str:
        return self.name


class SmallGroup(models.Model):
    name = models.CharField("nome", max_length=150, unique=True)
    description = models.TextField("descrição", blank=True)
    leaders = models.ManyToManyField(
        Person,
        verbose_name="líderes",
        related_name="led_small_groups",
        limit_choices_to={"person_type": Person.Type.MEMBER, "is_active": True},
    )
    participants = models.ManyToManyField(
        Person,
        verbose_name="participantes",
        related_name="small_groups",
        blank=True,
        limit_choices_to={"is_active": True},
    )
    is_active = models.BooleanField("ativo", default=True)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "pequeno grupo"
        verbose_name_plural = "pequenos grupos"

    def __str__(self) -> str:
        return self.name
