FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
PYTHONDONTWRITEBYTECODE=1 \
EASYOCR_MODULE_PATH=/root/.EasyOCR \
HF_HOME=/root/.cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import easyocr; easyocr.Reader(['ru', 'en'], gpu=False);  \
    from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

COPY api/*.py ./backend/api/
COPY db/*.py ./backend/db/
COPY ocr/*.py ./backend/ocr/
COPY rag/*.py ./backend/rag/
COPY service/*.py ./backend/service/
COPY config.py ./backend/

CMD ["python", "-m", "uvicorn", "backend.api.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]