from django.urls import path
from .views import appearance_list

urlpatterns = [path("", appearance_list, name="appearance_list")]
