# TODO понять, нужно ли здесь --no-cache-dir + проанализировать код.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EASYOCR_MODULE_PATH=/root/.EasyOCR \
    HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY app/api/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import easyocr; easyocr.Reader(['ru', 'en'], gpu=False); from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

COPY config.py ./
COPY app/api/*.py ./app/api/
COPY app/ocr/*.py ./app/ocr/
COPY db/*.py ./db/
COPY rag/*.py ./rag/

CMD ["python", "-m", "uvicorn", "app.api.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
