import asyncio
import logging
import os
from tempfile import TemporaryFile

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.filters import CommandStart
from aiogram.types import Message, Video
from redis.asyncio import Redis
from redis.exceptions import RedisError

import video_menu

router = Router()
router.message.filter(F.chat.type == ChatType.PRIVATE)
logger = logging.getLogger(__name__)

RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def video_url(user_id: int, video_id: str) -> str:
    return f"{RAG_API_URL}/users/{user_id}/videos/{video_id}"


async def recognize_video(
    bot: Bot,
    http: httpx.AsyncClient,
    video: Video,
    ocr_url: str,
) -> list[dict]:
    """OCR_URL принимает multipart-поле video и возвращает {"lines": [...]}."""
    with TemporaryFile() as file:
        await bot.download(video, destination=file)
        file.seek(0)

        response = await http.post(
            ocr_url,
            files={
                "video": (
                    video.file_name or "video.mp4",
                    file,
                    video.mime_type or "video/mp4",
                )
            },
        )

    response.raise_for_status()
    return response.json()["lines"]


@router.message(CommandStart())
async def start(message: Message):
    await message.answer(
        "Отправь видео с субтитрами. После обработки открой /videos, "
        "выбери ролик и задай вопрос. Через /videos можно сменить ролик."
    )


@router.message(F.video)
async def handle_video(
    message: Message,
    bot: Bot,
    http: httpx.AsyncClient,
    ocr_url: str,
):
    video = message.video
    title = (
        video.file_name
        or message.caption
        or f"Видео от {message.date:%d.%m.%Y %H:%M}"
    )[:256]

    url = video_url(message.from_user.id, video.file_unique_id)
    await message.answer("Видео получено. Распознаю субтитры.")

    try:
        lines = await recognize_video(bot, http, video, ocr_url)
        if not lines:
            await message.answer("В видео не удалось распознать субтитры.")
            return

        response = await http.put(
            f"{url}/subtitles",
            json={"lines": lines, "title": title},
        )
        response.raise_for_status()
    except Exception:
        logger.exception("Ошибка обработки видео %s", video.file_unique_id)
        await message.answer("Не удалось обработать видео. Попробуй отправить его ещё раз.")
        return

    await message.answer(f"Видео «{title}» готово. Выбери его в /videos.")


@router.message(F.text)
async def handle_question(
    message: Message,
    http: httpx.AsyncClient,
    selection: Redis,
):
    user_id = message.from_user.id
    original = message.reply_to_message

    # Явный ответ на видео относится к этому ролику и сохраняет
    # выбор из меню для следующих обычных сообщений.
    try:
        if original and original.video:
            video_id = original.video.file_unique_id
        else:
            video_id = await selection.get(video_menu.active_key(user_id))
    except RedisError:
        await message.answer("Не удалось прочитать выбор. Попробуй позже.")
        return

    if not video_id:
        await message.answer("Сначала выбери видео командой /videos.")
        return

    question = message.text.strip()
    if not 1 <= len(question) <= 4000:
        await message.answer("Введи вопрос длиной от 1 до 4000 символов.")
        return

    try:
        response = await http.post(
            f"{video_url(user_id, video_id)}/questions",
            json={"question": question},
        )

        if response.status_code == 404:
            await message.answer("Видео недоступно. Выбери другое через /videos.")
            return

        response.raise_for_status()
        answer = response.json()["answer"]
    except (httpx.HTTPError, ValueError, KeyError):
        logger.exception("Не удалось получить ответ по видео %s", video_id)
        await message.answer("Сервис ответов временно недоступен. Попробуй позже.")
        return

    for offset in range(0, len(answer), 2000):
        await message.answer(answer[offset:offset + 2000])


async def main():
    logging.basicConfig(level=logging.INFO)

    token = os.environ["BOT_TOKEN"]
    ocr_url = os.environ["OCR_URL"]
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

    dispatcher = Dispatcher()

    # /videos должен обрабатываться раньше общего обработчика F.text.
    dispatcher.include_router(video_menu.router)
    dispatcher.include_router(router)

    async with (
        Bot(token=token) as bot,
        Redis.from_url(redis_url, decode_responses=True) as selection,
        httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as http,
    ):
        await dispatcher.start_polling(
            bot,
            http=http,
            api_url=RAG_API_URL,
            selection=selection,
            ocr_url=ocr_url,
        )


if __name__ == "__main__":
    asyncio.run(main())