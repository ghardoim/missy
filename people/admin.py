from django.contrib import admin

from .models import FaceReference, Ministry, Person, SmallGroup


@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ["name", "person_type", "is_active", "facial_recognition_consent", "created_at"]
    list_filter = ["person_type", "is_active", "facial_recognition_consent"]
    search_fields = ["name", "email", "phone"]


@admin.register(FaceReference)
class FaceReferenceAdmin(admin.ModelAdmin):
    list_display = ["person", "created_at"]
    exclude = ["encoding"]
    readonly_fields = ["person", "image", "created_at", "updated_at"]

    def has_add_permission(self, request) -> bool:
        return False


@admin.register(Ministry)
class MinistryAdmin(admin.ModelAdmin):
    list_display = ["name", "is_active", "created_at"]
    list_filter = ["is_active"]
    search_fields = ["name"]
    filter_horizontal = ["leaders", "members"]


@admin.register(SmallGroup)
class SmallGroupAdmin(admin.ModelAdmin):
    list_display = ["name", "is_active", "created_at"]
    list_filter = ["is_active"]
    search_fields = ["name"]
    filter_horizontal = ["leaders", "participants"]
