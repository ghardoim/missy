from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    person = models.OneToOneField(
        "people.Person",
        verbose_name="pessoa vinculada",
        on_delete=models.SET_NULL,
        related_name="user_account",
        blank=True,
        null=True,
    )
