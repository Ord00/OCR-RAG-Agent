# Кеширует результаты OCR в Redis по SHA-256 содержимого видеофайла.

import hashlib
import json
import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError

from backend.config import TTL_DAYS


logger = logging.getLogger(__name__)


class VideoCache:
    def __init__(self, host: str, port: int, ttl_days: int = TTL_DAYS):
        self.client = Redis(
            host=host,
            port=port,
            decode_responses=True,
        )
        self.ttl_seconds = ttl_days * 86400

    """Строит ключ кеша по байтам видео независимо от имени файла."""
    @staticmethod
    def _key(video_bytes: bytes) -> str:
        digest = hashlib.sha256(video_bytes).hexdigest()
        return f"video:{digest}"

    """Читает сохранённый результат распознавания видео."""
    async def get_cached_chunks(self, video_bytes: bytes) -> list[dict] | None:
        key = self._key(video_bytes)

        try:
            value = await self.client.get(key)
            if value is None:
                return None

            chunks = json.loads(value)
            if isinstance(chunks, list):
                return chunks

            logger.warning("Некорректный формат OCR-кеша для %s", key)
            return None

        except (RedisError, ValueError):
            logger.exception("Не удалось прочитать OCR-кеш")
            return None

    """Сохраняет фрагменты в Redis с заданным TTL."""
    async def set_cached_chunks(
        self,
        video_bytes: bytes,
        chunks: list[dict],
    ) -> None:
        try:
            await self.client.set(
                self._key(video_bytes),
                json.dumps(chunks, ensure_ascii=False),
                ex=self.ttl_seconds,
            )
        except RedisError:
            logger.exception("Не удалось записать OCR-кеш")

    async def close(self) -> None:
        await self.client.aclose()