# Florence-2 OCR service: FastAPI in front of microsoft/Florence-2-large
# (pure PyTorch/transformers — no vLLM, no PaddlePaddle). ~1.5GB VRAM, fast,
# reads scene/overlay text and returns bounding boxes. Needs a GPU at runtime
# (nvidia-container-toolkit); falls back to CPU if no GPU is visible.
#
# Base provides torch + CUDA 12.4 (works under newer host drivers, incl. CUDA 13
# — drivers are backward compatible). Much smaller than the vLLM-based images.
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    MODEL_ID=microsoft/Florence-2-large \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
