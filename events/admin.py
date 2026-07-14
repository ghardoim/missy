from django.contrib import admin

from .models import Event


@admin.register(Event)
class EventAdmin(admin.ModelAdmin):
    list_display = ["title", "starts_at", "ends_at", "location", "is_active"]
    list_filter = ["is_active", "starts_at"]
    search_fields = ["title", "description", "location"]
