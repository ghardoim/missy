from django.db import models


class Appearance(models.Model):
    person = models.ForeignKey("people.Person", verbose_name="pessoa", on_delete=models.CASCADE, related_name="appearances")
    camera = models.ForeignKey("cameras.Camera", verbose_name="câmera", on_delete=models.PROTECT, related_name="appearances")
    detected_at = models.DateTimeField("detectado em")
    face_distance = models.FloatField("distância facial", blank=True, null=True)
    created_at = models.DateTimeField("criada em", auto_now_add=True)

    class Meta:
        ordering = ["-detected_at"]
        verbose_name = "aparição"
        verbose_name_plural = "aparições"
        indexes = [
            models.Index(fields=["person", "-detected_at"], name="appearance_person_date"),
            models.Index(fields=["camera", "-detected_at"], name="appearance_camera_date"),
            models.Index(fields=["-detected_at"], name="appearance_date"),
        ]

    def __str__(self) -> str:
        return f"{self.person} em {self.detected_at:%d/%m/%Y %H:%M}"
