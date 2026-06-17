# Florence-2 OCR Service

A **FastAPI** service in front of Microsoft **Florence-2-large** — a general
vision model (pure PyTorch/transformers, **no vLLM, no PaddlePaddle**). Runs the
`<OCR_WITH_REGION>` task, which reads text **anywhere in a natural image**
(broadcast overlays, scene text — not just documents) and returns it **with
bounding boxes**. Clients send an **image URL**; the service fetches the bytes,
runs the model, and returns the text regions.

Unlike the document-parser services (`glm-ocr-service`, `paddleocr-vl-service`),
Florence-2 does **not** gate OCR behind a layout/document detector, so it reads
overlay text on photos/video frames where those return empty. Same `/parse`
response shape, so the detector backend's OCR client works against it too.

## API

### `POST /parse` — text + bounding boxes
```json
{ "image_url": "https://df-detection.blr1.digitaloceanspaces.com/frames/frame_x.jpg" }
```
Response:
```json
{
  "text": "McILROY\nPAR 5\n516 M\n…",
  "blocks": [
    { "index": 0, "label": "text", "content": "McILROY",
      "bbox_2d": [70, 44, 250, 78], "quad": [70,44, 250,44, 250,78, 70,78] }
  ],
  "model": "microsoft/Florence-2-large",
  "timing_ms": { "download_ms": 120, "inference_ms": 350 }
}
```
- Florence-2 emits 8-point `quad_boxes`; we expose the raw `quad` and an
  axis-aligned `bbox_2d` `[x1,y1,x2,y2]` (min/max of the quad) so the shape
  matches the other OCR services.
- `label` is always `"text"` (this task is text-only); `content` is the
  recognized string; `index` is the detection order.

### `POST /ocr` — back-compat, text only
Same request body (`prompt` accepted but ignored). Returns `{ text, model, timing_ms }`.

### `GET /health`
```json
{ "status": "ok", "model_loaded": true, "model": "microsoft/Florence-2-large", "device": "cuda:0" }
```
`503 {"status":"loading"}` during the startup warmup; `503 {"status":"error", "error":...}` if load failed.

## Run

GPU recommended (`nvidia-container-toolkit`); falls back to CPU if no GPU is
visible. Tiny model (~1.5GB VRAM in fp16). First boot downloads the weights into
the HF cache — mount it to persist across restarts.

```bash
docker build -t <user>/florence2-ocr .
docker run -d --gpus all -p 8080:8080 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  --name florence2-ocr <user>/florence2-ocr

curl localhost:8080/health
curl -X POST localhost:8080/parse \
  -H 'content-type: application/json' \
  -d '{"image_url":"https://.../frame.jpg"}'
```

> **Version pin (important):** `transformers==4.49.0`. Florence-2's
> `trust_remote_code` model breaks on transformers ≥ 4.50 (loses
> `GenerationMixin` → `_supports_sdpa` / "Unrecognized configuration" errors).
> Don't bump `transformers` without testing.
>
> **Image size:** ~7–8GB (PyTorch CUDA base + transformers). No CUDA-library
> duplication like the Paddle+vLLM build.

## Wiring into the detector

Same as the other services — point `GLM_OCR_HOST` at this service and keep
`GLM_OCR_BOXES=1`; the `/parse` response shape is identical:
```
GLM_OCR_HOST=http://<this-service-host>:8080
GLM_OCR_BOXES=1
```

## Config (env)

| Var | Default | Notes |
|-----|---------|-------|
| `PORT` | `8080` | FastAPI listen port |
| `MODEL_ID` | `microsoft/Florence-2-large` | HF model id (`-base` is smaller/faster) |
| `MAX_NEW_TOKENS` | `1024` | generation cap |
| `NUM_BEAMS` | `3` | beam search width |
| `DOWNLOAD_TIMEOUT_SECONDS` | `30` | image fetch timeout |
| `MAX_IMAGE_BYTES` | `26214400` | 25 MB fetch cap |

# florence2-ocr
# florence-2-ocr-service
