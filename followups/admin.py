from django.contrib import admin

from .models import Discipleship


@admin.register(Discipleship)
class DiscipleshipAdmin(admin.ModelAdmin):
    list_display = ["person", "reason", "status", "discipler", "due_at"]
    list_filter = ["status", "discipler"]
    search_fields = ["person__name", "discipler__name", "reason"]
    autocomplete_fields = ["person", "discipler"]
