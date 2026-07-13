import uuid
from io import BytesIO

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import permission_required
from django.db.models import F
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import ensure_csrf_cookie
from PIL import Image, UnidentifiedImageError
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from recognition.services.frame_storage import FrameStorage

from .forms import CameraForm
from .models import Camera


@permission_required("cameras.view_camera", raise_exception=True)
def camera_list(request):
    return render(request, "cameras/camera_list.html", {"cameras": Camera.objects.all()})


def _camera_form(request, instance=None):
    form = CameraForm(request.POST or None, instance=instance)
    if request.method == "POST" and form.is_valid():
        camera = form.save()
        messages.success(request, "Câmera salva.")
        return redirect("camera_list")
    return render(request, "cameras/camera_form.html", {"form": form, "camera": instance})


@permission_required("cameras.add_camera", raise_exception=True)
def camera_create(request):
    return _camera_form(request)


@permission_required("cameras.change_camera", raise_exception=True)
def camera_update(request, pk):
    return _camera_form(request, get_object_or_404(Camera, pk=pk))


@permission_required("cameras.change_camera", raise_exception=True)
def camera_rotate_token(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    if request.method == "POST":
        camera.rotate_token()
        messages.success(request, "Token regenerado. Links antigos foram revogados.")
    return redirect("camera_list")


@ensure_csrf_cookie
@never_cache
def capture(request, identifier):
    camera = get_object_or_404(Camera, identifier=identifier, is_active=True)
    token = request.GET.get("token", "")
    if not camera.token_matches(token):
        return render(request, "cameras/capture_denied.html", status=403)
    return render(request, "cameras/capture.html", {"camera": camera, "token": token})


class FrameUploadView(APIView):
    authentication_classes = []
    permission_classes = [AllowAny]

    def post(self, request, identifier):
        try:
            camera = Camera.objects.get(identifier=identifier, is_active=True)
        except Camera.DoesNotExist:
            return Response({"detail": "Câmera inválida ou inativa."}, status=404)
        token = request.headers.get("X-Camera-Token", "")
        if not camera.token_matches(token):
            return Response({"detail": "Token inválido."}, status=403)
        content_type = (request.content_type or "").split(";", 1)[0]
        if content_type not in {"image/jpeg", "image/png"}:
            return Response({"detail": "Formato não permitido. Use JPEG ou PNG."}, status=415)
        content_length = request.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > settings.MAX_FRAME_UPLOAD_BYTES:
                    return Response({"detail": "Frame excede o limite permitido."}, status=413)
            except ValueError:
                return Response({"detail": "Content-Length inválido."}, status=400)
        content = request._request.body
        if not content or len(content) > settings.MAX_FRAME_UPLOAD_BYTES:
            return Response({"detail": "Frame vazio ou grande demais."}, status=413)
        try:
            image = Image.open(BytesIO(content))
            image_width, image_height = image.size
            image.verify()
            if image.format not in {"JPEG", "PNG"}:
                raise UnidentifiedImageError
        except (UnidentifiedImageError, OSError):
            return Response({"detail": "O conteúdo não é uma imagem válida."}, status=400)
        received_at = timezone.now()
        metadata = {
            "camera_identifier": str(camera.identifier),
            "received_at": received_at.isoformat(),
            "content_type": content_type,
            "size": len(content),
            "frame_id": str(uuid.uuid4()),
            "width": image_width,
            "height": image_height,
        }
        FrameStorage().store_latest(camera.identifier, content, metadata)
        Camera.objects.filter(pk=camera.pk).update(last_frame_received_at=received_at)
        return Response({"accepted": True, "frame_id": metadata["frame_id"]}, status=202)

    def get(self, request, identifier):
        try:
            camera = Camera.objects.get(identifier=identifier, is_active=True)
        except Camera.DoesNotExist:
            return Response({"detail": "Câmera inválida ou inativa."}, status=404)
        token = request.headers.get("X-Camera-Token", "")
        if not camera.token_matches(token):
            return Response({"detail": "Token inválido."}, status=403)
        result = FrameStorage().get_recognition_result(camera.identifier)
        return Response(result or {"frame_id": None, "faces": []})
