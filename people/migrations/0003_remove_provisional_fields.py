from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("people", "0002_person_is_provisional_facereference_is_provisional"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="person",
            name="is_provisional",
        ),
        migrations.RemoveField(
            model_name="facereference",
            name="is_provisional",
        ),
    ]
