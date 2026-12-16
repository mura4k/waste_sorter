"""HTTP API for the four-material Waste Sorter prototype."""

import asyncio
import logging
import math
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from waste_sorter.classes import DISPOSAL_HINTS, WasteClass
from waste_sorter.inference import (
    IMAGE_FORMATS,
    MAX_IMAGE_BYTES,
    PREPROCESSING_VERSION,
    InferenceModel,
    InvalidImageError,
    load_model,
)

DEFAULT_CHECKPOINT = Path("models/hw3/m1.pt")
CONFIDENCE_THRESHOLD = 0.80
UPLOAD_TIMEOUT_SECONDS = 10
LOGGER = logging.getLogger(__name__)

PredictionStatus = Literal["classified", "needs_review", "invalid_input", "unavailable"]


class PredictionResponse(BaseModel):
    request_id: str
    status: PredictionStatus
    material: str | None = None
    model_version: str | None = None
    preprocessing_version: str = PREPROCESSING_VERSION
    policy_version: None = None
    acceptance: Literal["unknown"] = "unknown"
    probabilities: dict[str, float] | None = None
    display_hint: str | None = None
    error_code: str | None = None


def _prediction_response(
    payload: PredictionResponse,
    started: float,
    status_code: int = 200,
    inference_ms: float | None = None,
) -> JSONResponse:
    headers = {
        "Cache-Control": "no-store",
        "X-Processing-Ms": f"{(time.perf_counter() - started) * 1000:.3f}",
    }
    if inference_ms is not None:
        headers["X-Inference-Ms"] = f"{inference_ms:.3f}"
    return JSONResponse(payload.model_dump(), status_code=status_code, headers=headers)


async def _read_image_body(request: Request) -> bytearray:
    contents = bytearray()
    async with asyncio.timeout(UPLOAD_TIMEOUT_SECONDS):
        async for chunk in request.stream():
            if len(contents) + len(chunk) > MAX_IMAGE_BYTES:
                raise InvalidImageError("payload_too_large")
            contents.extend(chunk)
    if not contents:
        raise InvalidImageError("empty_body")
    return contents


def create_app(checkpoint_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = None
        app.state.prediction_slot = asyncio.Lock()
        try:
            threads = int(os.environ.get("WASTE_SORTER_TORCH_THREADS", "2"))
            if threads < 1:
                raise ValueError("Expected at least one Torch thread")
            torch.set_num_threads(threads)
            path = checkpoint_path or Path(
                os.environ.get("WASTE_SORTER_CHECKPOINT", str(DEFAULT_CHECKPOINT))
            )
            app.state.model = load_model(path)
        except Exception as error:
            LOGGER.error("Model unavailable at startup (%s)", type(error).__name__)
        yield

    app = FastAPI(
        title="Waste Sorter",
        description=(
            "Research prototype for glass, metal, paper and plastic. "
            "Predictions are material estimates. Acceptance is unknown."
        ),
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz", responses={503: {"description": "Model unavailable"}})
    async def readiness(request: Request) -> JSONResponse:
        model: InferenceModel | None = request.app.state.model
        if model is None:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ready", "model_version": model.version})

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            400: {"model": PredictionResponse, "description": "Invalid image or request"},
            408: {"model": PredictionResponse, "description": "Upload timed out"},
            413: {"model": PredictionResponse, "description": "Byte or pixel limit exceeded"},
            415: {"model": PredictionResponse, "description": "Expected JPEG or PNG"},
            503: {"model": PredictionResponse, "description": "Model unavailable or busy"},
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    media_type: {"schema": {"type": "string", "format": "binary"}}
                    for media_type in IMAGE_FORMATS
                },
            },
        },
    )
    async def predict(request: Request) -> JSONResponse:
        started = time.perf_counter()
        request_id = str(uuid4())
        model: InferenceModel | None = request.app.state.model
        model_version = model.version if model is not None else None

        def error_response(
            code: str, http_status: int, status: PredictionStatus = "invalid_input"
        ) -> JSONResponse:
            return _prediction_response(
                PredictionResponse(
                    request_id=request_id,
                    status=status,
                    model_version=model_version,
                    error_code=code,
                ),
                started,
                http_status,
            )

        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type not in IMAGE_FORMATS:
            return error_response("unsupported_media_type", 415)
        content_length = request.headers.get("content-length")
        if content_length is not None:
            if not content_length.isascii() or not content_length.isdecimal():
                return error_response("invalid_content_length", 400)
            try:
                length = int(content_length)
            except ValueError:
                return error_response("invalid_content_length", 400)
            if length > MAX_IMAGE_BYTES:
                return error_response("payload_too_large", 413)

        if model is None:
            return error_response("model_unavailable", 503, "unavailable")

        # Bound buffers and CPU work to one prediction per process.
        slot = request.app.state.prediction_slot
        if slot.locked():
            return error_response("busy", 503, "unavailable")
        async with slot:
            try:
                contents = await _read_image_body(request)
            except InvalidImageError as error:
                code = str(error)
                return error_response(code, 413 if code == "payload_too_large" else 400)
            except ClientDisconnect:
                return error_response("upload_disconnected", 400)
            except TimeoutError:
                return error_response("upload_timeout", 408)

            try:
                probabilities, inference_ms = await run_in_threadpool(
                    model.predict, contents, media_type
                )
                if not all(math.isfinite(score) for score in probabilities.values()):
                    raise ValueError("Model produced a nonfinite score")
            except InvalidImageError as error:
                code = str(error)
                return error_response(code, 413 if code == "too_many_pixels" else 400)
            except Exception:
                LOGGER.error("Inference failed for request %s", request_id)
                return error_response("inference_failed", 503, "unavailable")

        best_class = max(probabilities, key=probabilities.__getitem__)
        classified = probabilities[best_class] >= CONFIDENCE_THRESHOLD
        hint = (
            DISPOSAL_HINTS[WasteClass(best_class)]
            if classified
            else "Проверьте маркировку или сделайте новое фото одного предмета."
        )
        return _prediction_response(
            PredictionResponse(
                request_id=request_id,
                status="classified" if classified else "needs_review",
                material=best_class if classified else None,
                model_version=model_version,
                probabilities=probabilities,
                display_hint=hint,
            ),
            started,
            inference_ms=inference_ms,
        )

    return app


app = create_app()
