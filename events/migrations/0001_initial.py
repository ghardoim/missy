from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="Event",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("title", models.CharField(max_length=200, verbose_name="título")),
                ("description", models.TextField(blank=True, verbose_name="descrição")),
                ("location", models.CharField(blank=True, max_length=200, verbose_name="local")),
                ("starts_at", models.DateTimeField(verbose_name="início")),
                ("ends_at", models.DateTimeField(blank=True, null=True, verbose_name="término")),
                ("is_active", models.BooleanField(default=True, verbose_name="ativo")),
                ("created_at", models.DateTimeField(auto_now_add=True, verbose_name="criado em")),
                ("updated_at", models.DateTimeField(auto_now=True, verbose_name="atualizado em")),
            ],
            options={
                "ordering": ["starts_at", "title"],
                "verbose_name": "evento",
                "verbose_name_plural": "eventos",
                "indexes": [
                    models.Index(fields=["starts_at"], name="event_start_date"),
                    models.Index(fields=["is_active", "starts_at"], name="event_active_start"),
                ],
            },
        ),
    ]
