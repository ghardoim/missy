from django.db.utils import OperationalError, ProgrammingError

from .models import SystemSettings


def system_settings(request):
    try:
        return {"installation_settings": SystemSettings.load()}
    except (OperationalError, ProgrammingError):
        return {"installation_settings": None}
