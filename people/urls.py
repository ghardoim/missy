from django.urls import path
from . import community_views, views

urlpatterns = [
    path("", views.person_list, name="person_list"),
    path("ministries/", community_views.MinistryListView.as_view(), name="ministry_list"),
    path("ministries/new/", community_views.MinistryCreateView.as_view(), name="ministry_create"),
    path("ministries/<int:pk>/", community_views.MinistryDetailView.as_view(), name="ministry_detail"),
    path("ministries/<int:pk>/edit/", community_views.MinistryUpdateView.as_view(), name="ministry_update"),
    path("small-groups/", community_views.SmallGroupListView.as_view(), name="small_group_list"),
    path("small-groups/new/", community_views.SmallGroupCreateView.as_view(), name="small_group_create"),
    path("small-groups/<int:pk>/", community_views.SmallGroupDetailView.as_view(), name="small_group_detail"),
    path("small-groups/<int:pk>/edit/", community_views.SmallGroupUpdateView.as_view(), name="small_group_update"),
    path("new/", views.person_create, name="person_create"),
    path("<int:pk>/", views.person_detail, name="person_detail"),
    path("<int:pk>/edit/", views.person_update, name="person_update"),
    path("<int:pk>/deactivate/", views.person_deactivate, name="person_deactivate"),
    path("<int:pk>/faces/add/", views.face_reference_add, name="face_reference_add"),
    path("faces/<int:pk>/delete/", views.face_reference_delete, name="face_reference_delete"),
    path("faces/<int:pk>/image/", views.face_reference_image, name="face_reference_image"),
]
