from django.apps import AppConfig


class PeopleConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "people"
    verbose_name = "Pessoas"

    def ready(self) -> None:
        from . import signals  # noqa: F401
