import asyncio
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.config import CACHE_HOST, CACHE_PORT
from backend.db.video_cache import VideoCache


router = APIRouter()
ocr_lock = asyncio.Lock()


@lru_cache(maxsize=1)
def get_reader():
    import easyocr

    return easyocr.Reader(["ru", "en"], gpu=False)


def extract_lines(video_bytes: bytes) -> list[dict]:
    from backend.ocr.ocr import extract_text_from_video

    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload.mp4"
        path.write_bytes(video_bytes)

        chunks = extract_text_from_video(
            video_path=str(path),
            ocr_reader=get_reader(),
        )

    # OCR фиксирует момент чтения надписи. Точная длительность её
    # показа неизвестна, поэтому сохраняем точечный таймкод.
    return [
        {
            "text": chunk.text,
            "start": chunk.start_sec,
            "end": chunk.start_sec,
        }
        for chunk in chunks
    ]


def normalize_cached_lines(chunks: list[dict]) -> list[dict]:
    """Поддерживает старый формат OcrChunk и новый формат RAG."""
    lines = []

    for chunk in chunks:
        if "start_sec" in chunk:
            start = chunk["start_sec"]
            lines.append({
                "text": chunk["text"],
                "start": start,
                "end": start,
            })
        else:
            lines.append({
                "text": chunk["text"],
                "start": chunk["start"],
                "end": chunk["end"],
            })

    return lines


@router.post("/recognize")
async def recognize(video: UploadFile):
    video_bytes = await video.read()
    if not video_bytes:
        raise HTTPException(status_code=422, detail="Видео пустое.")

    cache = VideoCache(host=CACHE_HOST, port=CACHE_PORT)

    try:
        # Один Reader используется одним вызовом OCR за раз. Повторный
        # запрос после ожидания сможет прочитать уже заполненный кеш.
        async with ocr_lock:
            cached = await cache.get_cached_chunks(video_bytes)
            if cached is not None:
                return {"lines": normalize_cached_lines(cached)}

            try:
                lines = await run_in_threadpool(extract_lines, video_bytes)
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Не удалось прочитать видео.",
                ) from exc

            await cache.set_cached_chunks(video_bytes, lines)
            return {"lines": lines}

    finally:
        await cache.close()