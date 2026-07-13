from django.urls import path
from . import views

urlpatterns = [
    path("", views.camera_list, name="camera_list"),
    path("new/", views.camera_create, name="camera_create"),
    path("<int:pk>/edit/", views.camera_update, name="camera_update"),
    path("<int:pk>/rotate-token/", views.camera_rotate_token, name="camera_rotate_token"),
    path("capture/<uuid:identifier>/", views.capture, name="camera_capture"),
    path("api/<uuid:identifier>/frames/", views.FrameUploadView.as_view(), name="camera_frame_upload"),
]
