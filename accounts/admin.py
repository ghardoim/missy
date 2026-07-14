from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import User


@admin.register(User)
class MissyUserAdmin(UserAdmin):
    fieldsets = UserAdmin.fieldsets + (
        ("Vínculo com pessoa", {"fields": ("person",)}),
    )
    autocomplete_fields = ["person"]
