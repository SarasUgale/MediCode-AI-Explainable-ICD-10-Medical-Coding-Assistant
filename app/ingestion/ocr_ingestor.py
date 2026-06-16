from pathlib import Path
from typing import Union

from app.core.config import configure_google_credentials

try:
    from google.cloud import vision
except ImportError:
    vision = None


ImageInput = Union[str, Path, bytes]

_vision_client = None


def _get_vision_client():
    global _vision_client

    if vision is None:
        raise ImportError(
            "google-cloud-vision is not installed. Add it to requirements and install dependencies."
        )

    if _vision_client is None:
        configure_google_credentials()
        _vision_client = vision.ImageAnnotatorClient()

    return _vision_client


def _read_image_bytes(image_input: ImageInput) -> bytes:
    if isinstance(image_input, bytes):
        return image_input

    image_path = Path(image_input)
    return image_path.read_bytes()


def extract_text_from_image(image_input: ImageInput) -> str:
    content = _read_image_bytes(image_input)
    client = _get_vision_client()
    image = vision.Image(content=content)
    response = client.text_detection(image=image)

    if response.error.message:
        raise RuntimeError(f"Vision API error: {response.error.message}")

    texts = response.text_annotations
    if not texts:
        return ""

    return texts[0].description.strip()
