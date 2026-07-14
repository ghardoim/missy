import django.db.models.deletion
from django.db import migrations, models


def migrate_discipler_accounts(apps, schema_editor):
    Discipleship = apps.get_model("followups", "Discipleship")

    for discipleship in Discipleship.objects.select_related("assigned_to__person"):
        user = discipleship.assigned_to
        if user is None or user.person is None or user.person.person_type != "MEMBER":
            raise RuntimeError(
                f"O acompanhamento {discipleship.pk} não possui um membro vinculado ao responsável."
            )
        if user.person_id == discipleship.person_id:
            raise RuntimeError(
                f"O acompanhamento {discipleship.pk} vincula a pessoa a ela mesma."
            )
        discipleship.discipler_id = user.person_id
        discipleship.save(update_fields=["discipler"])


class Migration(migrations.Migration):
    dependencies = [
        ("accounts", "0002_user_person"),
        ("followups", "0002_alter_followup_options_alter_followup_assigned_to_and_more"),
        ("people", "0005_ministry_smallgroup"),
    ]

    operations = [
        migrations.RenameModel(
            old_name="FollowUp",
            new_name="Discipleship",
        ),
        migrations.AddField(
            model_name="discipleship",
            name="discipler",
            field=models.ForeignKey(
                blank=True,
                limit_choices_to={"is_active": True, "person_type": "MEMBER"},
                null=True,
                on_delete=django.db.models.deletion.PROTECT,
                related_name="assigned_discipleships",
                to="people.person",
                verbose_name="discipulador",
            ),
        ),
        migrations.RunPython(migrate_discipler_accounts, migrations.RunPython.noop),
        migrations.RemoveField(
            model_name="discipleship",
            name="assigned_to",
        ),
        migrations.AlterField(
            model_name="discipleship",
            name="discipler",
            field=models.ForeignKey(
                limit_choices_to={"is_active": True, "person_type": "MEMBER"},
                on_delete=django.db.models.deletion.PROTECT,
                related_name="assigned_discipleships",
                to="people.person",
                verbose_name="discipulador",
            ),
        ),
        migrations.AlterField(
            model_name="discipleship",
            name="person",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="discipleships",
                to="people.person",
                verbose_name="pessoa discipulada",
            ),
        ),
        migrations.AlterModelOptions(
            name="discipleship",
            options={
                "ordering": ["status", "due_at", "-created_at"],
                "verbose_name": "discipulado",
                "verbose_name_plural": "discipulados",
            },
        ),
    ]
