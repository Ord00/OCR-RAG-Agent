FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EASYOCR_MODULE_PATH=/root/.EasyOCR \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip hf_transfer

COPY requirements.txt ./

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

RUN --mount=type=cache,target=/root/.cache/huggingface \
    --mount=type=cache,target=/root/.EasyOCR \
    --mount=type=secret,id=hf_token,required=false \
    if [ -f /run/secrets/hf_token ]; then \
        export HF_TOKEN="$(cat /run/secrets/hf_token)"; \
    fi; \
    python -c "import easyocr; easyocr.Reader(['ru', 'en'], gpu=False)" && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

COPY api/ ./api/
COPY db/ ./db/
COPY ocr/ ./ocr/
COPY rag/ ./rag/
COPY service/ ./service/
COPY config.py ./

CMD ["python", "-m", "uvicorn", "api.api:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]