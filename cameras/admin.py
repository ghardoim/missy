from django.contrib import admin

from .models import Camera


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ["name", "identifier", "is_active", "last_frame_received_at"]
    list_filter = ["is_active"]
    readonly_fields = ["identifier", "access_token", "last_frame_received_at", "created_at", "updated_at"]
