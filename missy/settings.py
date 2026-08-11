import os
from pathlib import Path

import dj_database_url

BASE_DIR = Path(__file__).resolve().parent.parent


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "unsafe-development-key")
DEBUG = env_bool("DJANGO_DEBUG", True)
ALLOWED_HOSTS = [host.strip() for host in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if host.strip()]
CSRF_TRUSTED_ORIGINS = [origin.strip() for origin in os.getenv("DJANGO_CSRF_TRUSTED_ORIGINS", "").split(",") if origin.strip()]
# Envia somente esquema/host/porta, sem caminhos ou tokens em query strings.
# `no-referrer` pode produzir `Origin: null` em submissões de formulário.
SECURE_REFERRER_POLICY = "origin"

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "accounts",
    "core",
    "people",
    "cameras",
    "appearances",
    "followups",
    "events",
    "recognition",
    "classrooms",
    "learning",
    "orion",
    "rewards",
    "notifications",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "missy.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE_DIR / "templates"],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.request",
        "django.contrib.auth.context_processors.auth",
        "django.contrib.messages.context_processors.messages",
        "core.context_processors.system_settings",
    ]},
}]
WSGI_APPLICATION = "missy.wsgi.application"
ASGI_APPLICATION = "missy.asgi.application"

DATABASES = {"default": dj_database_url.config(default=f"sqlite:///{BASE_DIR / 'db.sqlite3'}", conn_max_age=60)}
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
LANGUAGE_CODE = "pt-br"
TIME_ZONE = os.getenv("TIME_ZONE", "America/Sao_Paulo")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
}
MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
AUTH_USER_MODEL = "accounts.User"
LOGIN_URL = "login"
LOGIN_REDIRECT_URL = "dashboard"
LOGOUT_REDIRECT_URL = "login"

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
FRAME_TTL_SECONDS = int(os.getenv("FRAME_TTL_SECONDS", "120"))
FRAME_MAX_AGE_SECONDS = int(os.getenv("FRAME_MAX_AGE_SECONDS", "30"))
MAX_FRAME_UPLOAD_BYTES = int(os.getenv("MAX_FRAME_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_FACE_REFERENCE_BYTES = int(os.getenv("MAX_FACE_REFERENCE_BYTES", str(5 * 1024 * 1024)))
ACV_MAX_ASSET_BYTES = int(os.getenv("ACV_MAX_ASSET_BYTES", str(25 * 1024 * 1024)))
ACV_ORION_ERROR_THRESHOLD = int(os.getenv("ACV_ORION_ERROR_THRESHOLD", "2"))
ACV_ORION_COMPETENCY_THRESHOLD = float(os.getenv("ACV_ORION_COMPETENCY_THRESHOLD", "60"))
RECOGNITION_WORKER_SLEEP_SECONDS = float(os.getenv("RECOGNITION_WORKER_SLEEP_SECONDS", "1"))

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": ["rest_framework.authentication.SessionAuthentication"],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
}
