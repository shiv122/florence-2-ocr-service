"""
Florence-2 OCR service — scene/overlay OCR that returns text AND bounding boxes.

FastAPI in front of Microsoft **Florence-2-large** (a general vision model, pure
PyTorch/transformers — no vLLM, no PaddlePaddle). Runs the `<OCR_WITH_REGION>`
task, which reads text anywhere in a natural image (broadcast overlays, scene
text — NOT just documents) and returns it with quadrilateral boxes. Clients send
an IMAGE URL; we fetch the bytes, run the model, and return regions with boxes.

    POST /parse  { image_url }
              -> { text, blocks: [ { index, label, content,
                                     bbox_2d: [x1,y1,x2,y2], quad: [x1..y4] } ],
                   model, timing_ms: { download_ms, inference_ms } }

    POST /ocr    { image_url, prompt?, ... }   # back-compat: text only.
    GET  /health -> { status: ok | loading | error, model_loaded: bool }

Florence-2 emits 8-point `quad_boxes` (polygons). We expose the raw `quad` and
also an axis-aligned `bbox_2d` [x1,y1,x2,y2] (min/max of the quad) so the
response shape matches glm-ocr-service / paddleocr-vl-service — the same backend
client works against all three. `label` is always "text" (this task only does
text); `content` is the recognized string.
"""

from __future__ import annotations

import io
import os
import threading
import time

import httpx
import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_ID = os.getenv("MODEL_ID", "microsoft/Florence-2-large")
TASK = "<OCR_WITH_REGION>"
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "1024"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "3"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(25 * 1024 * 1024)))
DOWNLOAD_TIMEOUT = float(os.getenv("DOWNLOAD_TIMEOUT_SECONDS", "30"))

app = FastAPI(title="Florence-2 OCR Service", version="1.0.0")

_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

# The model loads once (background warmup at startup). _INFER_LOCK serializes
# generate() — a single model instance isn't safe to call from many threads.
_MODEL = None
_PROC = None
_ERROR: str | None = None
_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()


def _load():
    global _MODEL, _PROC, _ERROR
    if _MODEL is None:
        with _LOAD_LOCK:
            if _MODEL is None:
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        MODEL_ID, torch_dtype=_DTYPE, trust_remote_code=True
                    ).to(_DEVICE)
                    model.eval()
                    proc = AutoProcessor.from_pretrained(
                        MODEL_ID, trust_remote_code=True
                    )
                    _MODEL, _PROC = model, proc
                    _ERROR = None
                except Exception as e:  # noqa: BLE001
                    _ERROR = str(e)
                    raise
    return _MODEL, _PROC


@app.on_event("startup")
def _warmup():
    def _go():
        try:
            _load()
        except Exception:  # noqa: BLE001 - recorded in _ERROR, surfaced via /health
            pass

    threading.Thread(target=_go, daemon=True).start()


class OcrRequest(BaseModel):
    image_url: str
    # Accepted for API compatibility but ignored (the task is fixed OCR).
    prompt: str | None = None
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None


@app.get("/health")
def health():
    if _MODEL is not None:
        return {"status": "ok", "model_loaded": True, "model": MODEL_ID, "device": _DEVICE}
    if _ERROR is not None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "model_loaded": False, "error": _ERROR},
        )
    return JSONResponse(
        status_code=503, content={"status": "loading", "model_loaded": False}
    )


def _fetch_image(url: str) -> tuple[bytes | None, JSONResponse | None]:
    try:
        with httpx.stream(
            "GET", url, timeout=DOWNLOAD_TIMEOUT, follow_redirects=True
        ) as resp:
            if resp.status_code != 200:
                return None, JSONResponse(
                    status_code=400,
                    content={"error": f"image fetch returned HTTP {resp.status_code}"},
                )
            data = bytearray()
            for chunk in resp.iter_bytes():
                data.extend(chunk)
                if len(data) > MAX_IMAGE_BYTES:
                    return None, JSONResponse(
                        status_code=413,
                        content={"error": f"image exceeds {MAX_IMAGE_BYTES} bytes"},
                    )
            return bytes(data), None
    except Exception as e:  # noqa: BLE001
        return None, JSONResponse(
            status_code=400, content={"error": f"failed to fetch image: {e}"}
        )


def _quad_to_bbox(quad) -> list | None:
    """8-point polygon [x1,y1,..,x4,y4] -> axis-aligned [xmin,ymin,xmax,ymax]."""
    try:
        xs = [float(quad[i]) for i in range(0, len(quad), 2)]
        ys = [float(quad[i]) for i in range(1, len(quad), 2)]
        return [int(round(min(xs))), int(round(min(ys))),
                int(round(max(xs))), int(round(max(ys)))]
    except (TypeError, ValueError, IndexError):
        return None


def _run(image_bytes: bytes) -> tuple[str, list, int]:
    model, proc = _load()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = proc(text=TASK, images=image, return_tensors="pt").to(_DEVICE, _DTYPE)

    with _INFER_LOCK, torch.inference_mode():
        t0 = time.monotonic()
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            do_sample=False,
        )
        inference_ms = int((time.monotonic() - t0) * 1000)

    decoded = proc.batch_decode(generated, skip_special_tokens=False)[0]
    parsed = proc.post_process_generation(
        decoded, task=TASK, image_size=(image.width, image.height)
    )
    res = parsed.get(TASK, {}) or {}
    quads = res.get("quad_boxes") or []
    labels = res.get("labels") or []

    blocks = []
    for i, (quad, label) in enumerate(zip(quads, labels)):
        content = (str(label) if label is not None else "").replace("</s>", "").strip()
        try:
            quad_int = [int(round(float(x))) for x in quad]
        except (TypeError, ValueError):
            quad_int = None
        blocks.append(
            {
                "index": i,
                "label": "text",
                "content": content,
                "bbox_2d": _quad_to_bbox(quad),
                "quad": quad_int,
            }
        )
    text = "\n".join(b["content"] for b in blocks if b["content"])
    return text, blocks, inference_ms


@app.post("/parse")
def parse(req: OcrRequest):
    """OCR with regions: returns recognized text AND per-text-region boxes."""
    if not req.image_url:
        return JSONResponse(status_code=422, content={"error": "image_url is required"})

    t0 = time.monotonic()
    image_bytes, err = _fetch_image(req.image_url)
    if err is not None:
        return err
    download_ms = int((time.monotonic() - t0) * 1000)

    try:
        text, blocks, inference_ms = _run(image_bytes)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(
            status_code=502, content={"error": f"Florence-2 OCR failed: {e}"}
        )

    return {
        "text": text,
        "blocks": blocks,
        "model": req.model or MODEL_ID,
        "timing_ms": {"download_ms": download_ms, "inference_ms": inference_ms},
    }


@app.post("/ocr")
def ocr(req: OcrRequest):
    """Back-compat text-only endpoint. Runs the same task, drops the boxes."""
    out = parse(req)
    if isinstance(out, JSONResponse):
        return out
    return {
        "text": out["text"],
        "model": out["model"],
        "timing_ms": out["timing_ms"],
    }
