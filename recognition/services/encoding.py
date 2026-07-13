from dataclasses import dataclass
from io import BytesIO

import face_recognition
from django.core.exceptions import ValidationError
from PIL import Image, UnidentifiedImageError


class FaceEncodingError(ValidationError):
    pass


def encoding_from_image_bytes(content: bytes) -> list[float]:
    try:
        image = Image.open(BytesIO(content))
        image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise FaceEncodingError("O arquivo enviado não é uma imagem válida.") from exc

    image_array = face_recognition.load_image_file(BytesIO(content))
    locations = face_recognition.face_locations(image_array)
    if not locations:
        raise FaceEncodingError("Nenhum rosto foi encontrado na imagem.")
    if len(locations) > 1:
        raise FaceEncodingError("A imagem deve conter exatamente um rosto; foram encontrados vários.")
    encodings = face_recognition.face_encodings(image_array, known_face_locations=locations)
    if len(encodings) != 1:
        raise FaceEncodingError("Não foi possível gerar o encoding do rosto.")
    return encodings[0].astype(float).tolist()


def create_face_reference(*, person, uploaded_file):
    from people.models import FaceReference

    content = uploaded_file.read()
    uploaded_file.seek(0)
    encoding = encoding_from_image_bytes(content)
    reference = FaceReference(person=person, image=uploaded_file, encoding=encoding)
    reference.full_clean()
    reference.save()
    return reference
