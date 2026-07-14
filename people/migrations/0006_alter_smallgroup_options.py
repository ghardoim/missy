from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("people", "0005_ministry_smallgroup"),
    ]

    operations = [
        migrations.AlterModelOptions(
            name="smallgroup",
            options={
                "ordering": ["name"],
                "verbose_name": "PGM",
                "verbose_name_plural": "PGMs",
            },
        ),
    ]
