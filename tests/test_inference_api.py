import io
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
models = pytest.importorskip("torchvision.models")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from waste_sorter.api import create_app  # noqa: E402
from waste_sorter.inference import (  # noqa: E402
    IMAGE_SIZE,
    MAX_IMAGE_BYTES,
    SUPPORTED_CLASSES,
    WEIGHTS,
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("serving") / "m1.pt"
    network = models.mobilenet_v3_small(weights=None, num_classes=len(SUPPORTED_CLASSES))
    with torch.no_grad():
        network.classifier[-1].weight.zero_()
        network.classifier[-1].bias.copy_(torch.tensor([8.0, 0.0, 0.0, 0.0]))
    torch.save(
        {
            "metadata": {
                "architecture": "mobilenet_v3_small",
                "weights": WEIGHTS.name,
                "image_size": IMAGE_SIZE,
                "classes": list(SUPPORTED_CLASSES),
            },
            "state_dict": network.state_dict(),
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def client(checkpoint):
    with TestClient(create_app(checkpoint)) as http:
        yield http


def image_bytes(format_name, *, blank=False, size=(100, 100)):
    image = Image.new("RGB", size, "white")
    if not blank:
        image.paste("black", (0, 0, size[0] // 2, size[1]))
    with io.BytesIO() as buffer:
        image.save(buffer, format=format_name)
        return buffer.getvalue()


@pytest.mark.parametrize(("format_name", "mime"), [("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_predict_uses_loaded_checkpoint_and_returns_versions(client, format_name, mime):
    ready = client.get("/readyz")
    assert ready.status_code == 200
    response = client.post(
        "/predict", content=image_bytes(format_name), headers={"Content-Type": mime}
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["material"]) == ("classified", "glass")
    assert body["acceptance"] == "unknown"
    assert body["policy_version"] is None
    assert body["model_version"] == ready.json()["model_version"]
    assert body["model_version"].startswith("sha256:")
    assert set(body["probabilities"]) == set(SUPPORTED_CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert float(response.headers["X-Inference-Ms"]) > 0
    assert float(response.headers["X-Processing-Ms"]) >= float(response.headers["X-Inference-Ms"])
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize(
    ("raw", "mime", "status", "code"),
    [
        (b"example", "text/plain", 415, "unsupported_media_type"),
        (b"", "image/png", 400, "empty_body"),
        (b"not an image", "image/jpeg", 400, "corrupt_image"),
        (image_bytes("PNG"), "image/jpeg", 400, "format_mismatch"),
        (image_bytes("PNG", blank=True), "image/png", 400, "empty_image"),
    ],
)
def test_invalid_input_never_gets_a_class(client, raw, mime, status, code):
    response = client.post("/predict", content=raw, headers={"Content-Type": mime})
    assert response.status_code == status
    body = response.json()
    assert (body["status"], body["error_code"]) == ("invalid_input", code)
    assert body["material"] is None
    assert body["probabilities"] is None


def test_stream_limit_without_content_length(client):
    def chunks():
        yield b"x" * MAX_IMAGE_BYTES
        yield b"x"

    response = client.post("/predict", content=chunks(), headers={"Content-Type": "image/jpeg"})
    assert response.status_code == 413
    assert response.json()["error_code"] == "payload_too_large"


def test_decoded_pixel_limit(client):
    response = client.post(
        "/predict",
        content=image_bytes("PNG", size=(4000, 3001)),
        headers={"Content-Type": "image/png"},
    )
    assert response.status_code == 413
    assert response.json()["error_code"] == "too_many_pixels"


def test_low_confidence_returns_no_material(client, monkeypatch):
    estimate = dict.fromkeys(SUPPORTED_CLASSES, 0.25)
    monkeypatch.setattr(client.app.state.model, "predict", lambda *args: (estimate, 0.1))
    response = client.post(
        "/predict", content=image_bytes("JPEG"), headers={"Content-Type": "image/jpeg"}
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["material"]) == ("needs_review", None)
    assert body["acceptance"] == "unknown"


def test_concurrent_request_gets_explicit_busy_status(client, monkeypatch):
    original_predict = client.app.state.model.predict
    started = Event()
    release = Event()

    def wait_for_release(*args):
        started.set()
        if not release.wait(5):
            raise TimeoutError("Test did not release first prediction")
        return original_predict(*args)

    monkeypatch.setattr(client.app.state.model, "predict", wait_for_release)
    payload = image_bytes("JPEG")
    headers = {"Content-Type": "image/jpeg"}
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post, "/predict", content=payload, headers=headers)
        try:
            assert started.wait(5)
            busy = client.post("/predict", content=payload, headers=headers)
            assert busy.status_code == 503
            assert busy.json()["error_code"] == "busy"
            assert busy.json()["material"] is None
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200


def test_missing_checkpoint_is_alive_but_unavailable(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pt")) as http:
        assert http.get("/healthz").status_code == 200
        assert http.get("/readyz").status_code == 503
        response = http.post(
            "/predict", content=image_bytes("JPEG"), headers={"Content-Type": "image/jpeg"}
        )
    assert response.status_code == 503
    assert (response.json()["status"], response.json()["material"]) == ("unavailable", None)
    assert response.json()["error_code"] == "model_unavailable"
