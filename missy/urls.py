from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import include, path

admin.site.site_header = "Administração do Missy"
admin.site.site_title = "Missy"
admin.site.index_title = "Administração"

urlpatterns = [
    path("admin/", admin.site.urls),
    path("login/", auth_views.LoginView.as_view(), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("", include("core.urls")),
    path("people/", include("people.urls")),
    path("cameras/", include("cameras.urls")),
    path("appearances/", include("appearances.urls")),
    path("discipleships/", include("followups.urls")),
    path("events/", include("events.urls")),
    path("acv/", include("learning.urls")),
    path("api/acv/v1/", include("learning.api_urls")),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
