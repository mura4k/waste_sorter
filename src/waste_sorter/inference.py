"""CPU inference and preprocessing for the four-material MobileNetV3 model."""

import hashlib
import io
import struct
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
IMAGE_SIZE = 160
SUPPORTED_CLASSES = ("glass", "metal", "paper", "plastic")
PREPROCESSING_VERSION = "rgb-exif-bilinear-160-imagenet-v1"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}

_PRESET = WEIGHTS.transforms()
_RESIZE = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.PILToTensor(),
    ]
)
_NORMALIZE = transforms.Compose(
    [
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(_PRESET.mean, _PRESET.std),
    ]
)


def resize_image(image: Image.Image) -> torch.Tensor:
    """Return a uint8 CHW tensor after EXIF orientation, RGB conversion and resize."""
    return _RESIZE(ImageOps.exif_transpose(image).convert("RGB"))


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """Scale uint8 pixels and apply ImageNet normalization."""
    return _NORMALIZE(image)


class InvalidImageError(ValueError):
    """The submitted image failed an input validation check."""


def decode_image(contents: bytes | bytearray, media_type: str) -> torch.Tensor:
    """Check the declared type, dimensions and contents before producing model input."""
    expected_format = IMAGE_FORMATS.get(media_type)
    if expected_format is None:
        raise InvalidImageError("unsupported_media_type")
    if len(contents) > MAX_IMAGE_BYTES:
        raise InvalidImageError("payload_too_large")

    try:
        with Image.open(io.BytesIO(contents), formats=list(IMAGE_FORMATS.values())) as image:
            if image.format != expected_format:
                raise InvalidImageError("format_mismatch")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImageError("too_many_pixels")
            if getattr(image, "is_animated", False):
                raise InvalidImageError("animated_image")
            image.verify()
        with Image.open(io.BytesIO(contents), formats=[expected_format]) as image:
            image.load()
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if has_alpha and image.convert("RGBA").getchannel("A").getextrema()[1] == 0:
                raise InvalidImageError("empty_image")
            resized = resize_image(image)
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as error:
        raise InvalidImageError("too_many_pixels") from error
    except (OSError, ValueError, SyntaxError, EOFError, struct.error) as error:
        raise InvalidImageError("corrupt_image") from error

    if torch.equal(resized.amin(dim=(1, 2)), resized.amax(dim=(1, 2))):
        raise InvalidImageError("empty_image")
    return resized


class InferenceModel:
    """Loaded model and immutable fingerprint of its checkpoint."""

    def __init__(self, model: nn.Module, version: str) -> None:
        self.model = model
        self.version = version

    @torch.inference_mode()
    def predict(
        self, contents: bytes | bytearray, media_type: str
    ) -> tuple[dict[str, float], float]:
        pixels = decode_image(contents, media_type)
        tensor = normalize_image(pixels.unsqueeze(0))
        started = time.perf_counter()
        scores = self.model(tensor).softmax(dim=1)[0].tolist()
        elapsed_ms = (time.perf_counter() - started) * 1000
        return dict(zip(SUPPORTED_CLASSES, scores, strict=True)), elapsed_ms


def load_model(checkpoint_path: Path) -> InferenceModel:
    """Read the HW3 checkpoint without network access and load its CPU weights."""
    payload = checkpoint_path.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint")
    metadata = checkpoint.get("metadata")
    state = checkpoint.get("state_dict")
    if not isinstance(metadata, dict) or not isinstance(state, dict):
        raise ValueError("Missing checkpoint metadata or state_dict")
    expected = {
        "architecture": "mobilenet_v3_small",
        "weights": WEIGHTS.name,
        "image_size": IMAGE_SIZE,
        "classes": list(SUPPORTED_CLASSES),
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported architecture, preprocessing or class order")
    if not all(
        isinstance(value, torch.Tensor) and torch.isfinite(value).all() for value in state.values()
    ):
        raise ValueError("Invalid tensor in checkpoint")
    model = mobilenet_v3_small(weights=None, num_classes=len(SUPPORTED_CLASSES))
    model.load_state_dict(state, strict=True)
    model.eval()
    return InferenceModel(model, f"sha256:{hashlib.sha256(payload).hexdigest()}")
