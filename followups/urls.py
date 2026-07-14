from django.urls import path
from . import views

urlpatterns = [
    path("", views.discipleship_list, name="discipleship_list"),
    path("new/", views.discipleship_create, name="discipleship_create"),
    path("<int:pk>/edit/", views.discipleship_update, name="discipleship_update"),
]
