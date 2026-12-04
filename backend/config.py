import os
from pathlib import Path


# redis
CACHE_HOST = os.getenv("CACHE_HOST", "localhost")
CACHE_PORT = int(os.getenv("CACHE_PORT", "6379"))
TTL_DAYS = int(os.getenv("TTL_DAYS", "7"))

# milvus
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "19530"))

# ocr
SAMPLE_INTERVAL_SEC = float(os.getenv("SAMPLE_INTERVAL_SEC", "1.0"))
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.5"))
DEDUP_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.8"))

# rag
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cuda")
LLM_MODEL = os.getenv("LLM_MODEL", "ollama:qwen3.5:9b")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")

CHUNK_SECONDS = float(os.getenv("CHUNK_SECONDS", "40"))
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "800"))
OVERLAP_LINES = int(os.getenv("OVERLAP_LINES", "1"))
TOP_K = int(os.getenv("TOP_K", "5"))

# video catalog
CATALOG_PATH = Path(os.getenv("VIDEO_CATALOG", "./video_catalog.sqlite3"))