from django.core.exceptions import ValidationError
from django.db import models


class SystemSettings(models.Model):
    church_name = models.CharField("nome da igreja", max_length=200, default="Minha Igreja")
    logo = models.ImageField("logo", upload_to="system/", blank=True)
    phone = models.CharField("telefone", max_length=30, blank=True)
    email = models.EmailField("e-mail", blank=True)
    address = models.TextField("endereço", blank=True)
    timezone = models.CharField("fuso horário", max_length=64, default="America/Sao_Paulo")
    default_absence_threshold_days = models.PositiveIntegerField("limite padrão de ausência (dias)", default=30)
    appearance_deduplication_minutes = models.PositiveIntegerField("janela de deduplicação (minutos)", default=10)
    recognition_tolerance = models.FloatField("tolerância do reconhecimento", default=0.6)
    created_at = models.DateTimeField("criado em", auto_now_add=True)
    updated_at = models.DateTimeField("atualizado em", auto_now=True)

    class Meta:
        verbose_name = "configuração do sistema"
        verbose_name_plural = "configurações do sistema"
        constraints = [models.CheckConstraint(condition=models.Q(pk=1), name="system_settings_singleton_pk")]

    @classmethod
    def load(cls) -> "SystemSettings":
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj

    def clean(self) -> None:
        if self.pk not in (None, 1):
            raise ValidationError("Só pode existir uma configuração do sistema.")
        if not 0 <= self.recognition_tolerance <= 1:
            raise ValidationError({"recognition_tolerance": "A tolerância deve estar entre 0 e 1."})

    def save(self, *args, **kwargs) -> None:
        self.pk = 1
        self.full_clean()
        super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):
        raise ValidationError("A configuração do sistema não pode ser excluída.")

    def __str__(self) -> str:
        return self.church_name
