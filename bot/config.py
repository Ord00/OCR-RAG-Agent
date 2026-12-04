import os


# video list in bot
PAGE_SIZE = int(os.getenv("PAGE_SIZE", "5"))

# rag_api_url
RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")