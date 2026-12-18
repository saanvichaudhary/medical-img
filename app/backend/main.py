"""Reading-queue web app: JSON API plus the static page.

Uploaded images stay in memory. The file arrives as the raw request body because
multipart parsing would spill uploads over 1 MB to a temporary file.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.plugins.base import Plugin, PluginUnavailable
from app.plugins.tb_vgg19 import TbVgg19

from . import replay
from .rules import DEFAULT_THR

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 50_000_000
PREVIEW_SIZE = 1024

Threshold = Annotated[float, Field(ge=0.5, le=0.99)]

app = FastAPI(title="TB reading queue (research prototype)")
plugin: Plugin = TbVgg19()


class QueueRequest(BaseModel):
    run: str = replay.DEFAULT_RUN
    site: str | None = None
    thr: Threshold = DEFAULT_THR
    site_thr: dict[str, Threshold] = {}
    share: Annotated[float, Field(gt=0, lt=1)] | None = None  # TB share for the impact


def _check_run(run: str, site: str | None = None) -> None:
    try:
        known = [s["name"] for s in replay.sources(run)]
    except KeyError:
        raise HTTPException(404, "Unknown run.") from None
    if site is not None and site not in known:
        raise HTTPException(404, "This run has no cases from that site.")


@app.get("/api/runs")
def get_runs() -> dict:
    return {
        "default": replay.DEFAULT_RUN,
        "default_thr": DEFAULT_THR,
        "runs": [{"name": r, "sources": replay.sources(r)} for r in replay.list_runs()],
    }


@app.post("/api/queue")
def post_queue(body: QueueRequest) -> dict:
    _check_run(body.run, body.site)
    return replay.queue(body.run, body.site, body.thr, body.site_thr, body.share)


@app.get("/api/site")
def get_site(run: str, site: str) -> dict:
    _check_run(run, site)
    return replay.site_curve(run, site)


@app.get("/api/image/{run}/{case_id}")
def get_image(run: str, case_id: str) -> Response:
    _check_run(run)
    path = replay.find_image(run, case_id)
    if path is None:
        raise HTTPException(404, "No image for this case.")
    # The originals are about 5 MB each, so send the same small copy as Live does.
    return Response(_preview(read_image(path.read_bytes())), media_type="image/png")


def read_image(data: bytes) -> np.ndarray:
    """Decode to 8-bit grayscale. Only pixels are kept, so metadata is dropped."""
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as img:
            if img.width * img.height > MAX_PIXELS:
                raise HTTPException(413, "This image has too many pixels.")
            img = ImageOps.exif_transpose(img)
            if img.mode.startswith("I"):  # 16-bit PNG
                return (np.asarray(img).astype(np.int64) >> 8).clip(0, 255).astype(np.uint8)
            return np.asarray(img.convert("L"))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError):
        raise HTTPException(415, "Please choose a PNG or JPEG image.") from None


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _preview(pixels: np.ndarray) -> bytes:
    img = Image.fromarray(pixels)
    img.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def _predict(data: bytes, thr: float) -> dict:
    pixels = read_image(data)
    try:
        result = plugin.predict(pixels)
    except PluginUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    case = replay.describe({
        "id": "Uploaded image", "p": result["score"], "mc_std": result["mc_std"],
        "entropy": result["entropy"], "lung_frac": None,
    }, thr)
    heatmap = result["heatmap_png"]
    return {**case, "in_scope": result["in_scope"], "image": _data_url(_preview(pixels)),
            "heatmap": _data_url(heatmap) if heatmap else None}


@app.get("/api/live")
def get_live() -> dict:
    problem = plugin.status()
    return {"model": plugin.name, "available": problem is None, "message": problem}


@app.post("/api/live")
async def post_live(request: Request,
                    thr: Annotated[float, Query(ge=0.5, le=0.99)] = DEFAULT_THR) -> dict:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "This file is larger than 30 MB.")
    return await run_in_threadpool(_predict, bytes(data), thr)


app.mount("/", StaticFiles(directory=FRONTEND, html=True))
