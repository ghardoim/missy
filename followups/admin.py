from django.contrib import admin

from .models import FollowUp


@admin.register(FollowUp)
class FollowUpAdmin(admin.ModelAdmin):
    list_display = ["person", "reason", "status", "assigned_to", "due_at"]
    list_filter = ["status", "assigned_to"]
    search_fields = ["person__name", "reason"]
