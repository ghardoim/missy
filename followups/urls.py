from django.urls import path
from . import views

urlpatterns = [
    path("", views.followup_list, name="followup_list"),
    path("new/", views.followup_create, name="followup_create"),
    path("<int:pk>/edit/", views.followup_update, name="followup_update"),
]
