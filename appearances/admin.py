from django.contrib import admin

from .models import Appearance


@admin.register(Appearance)
class AppearanceAdmin(admin.ModelAdmin):
    list_display = ["person", "camera", "detected_at", "face_distance"]
    list_filter = ["camera", "detected_at"]
    search_fields = ["person__name"]
    readonly_fields = ["created_at"]
