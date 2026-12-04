# Запускает Telegram-бота, принимает видеофайлы и отправляет вопросы к выбранному видео.

import asyncio
import logging
import os
from tempfile import TemporaryFile

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType
from aiogram.filters import CommandStart
from aiogram.types import Message, Video
from aiogram.exceptions import TelegramAPIError
from redis.asyncio import Redis
from redis.exceptions import RedisError

import video_menu
from youtube.youtube import router as youtube_router
from config import RAG_API_URL

router = Router()
router.message.filter(F.chat.type == ChatType.PRIVATE)

logger = logging.getLogger(__name__)


def video_url(user_id: int, video_id: str) -> str:
    """Формирует базовый URL API для одного видео пользователя."""
    return f"{RAG_API_URL}/users/{user_id}/videos/{video_id}"


async def recognize_video(
        bot: Bot,
        http: httpx.AsyncClient,
        video: Video,
        ocr_url: str,
) -> list[dict]:
    """Скачивает видео из Telegram и передаёт его в сервис OCR.

    Сохраняет байты во временный файл, возвращает указатель к началу
    и отправляет файл в поле video multipart-запроса.

    Args:
        bot: Клиент Telegram, через который скачивается вложение.
        http: Асинхронный клиент для запроса к сервису OCR.
        video: Видеовложение из сообщения Telegram.
        ocr_url: Полный адрес маршрута распознавания.

    Returns:
        Строки с текстом и таймкодами из поля lines ответа OCR.

    Raises:
        TelegramAPIError: Telegram отклонил запрос на получение файла.
        httpx.HTTPError: Сбой HTTP-запроса или ошибочный статус ответа OCR.
        ValueError: Ответ OCR не удалось декодировать как JSON.
        KeyError: В ответе OCR отсутствует поле lines.
    """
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
    """Отправляет инструкцию по загрузке видео и выбору ролика через /videos."""
    await message.answer(
        "Отправь видеофайл или ссылку на ролик YouTube отдельным сообщением. "
        "После обработки открой /videos, выбери ролик и задай вопрос."
    )


@router.message(F.video)
async def handle_video(
        message: Message,
        bot: Bot,
        http: httpx.AsyncClient,
        ocr_url: str,
):
    """Распознаёт текст в видеовложении и отправляет строки на индексацию.

    Выбирает название из имени файла, подписи или даты сообщения. Использует
    file_unique_id как идентификатор ролика в каталоге пользователя. Если
    текст отсутствует или обработка завершилась ошибкой, сообщает об этом в чат.

    Args:
        message: Сообщение с вложением video.
        bot: Клиент Telegram для скачивания файла.
        http: HTTP-клиент для распознавания и индексации.
        ocr_url: Полный адрес маршрута OCR.
    """
    video = message.video
    title = (
            video.file_name
            or message.caption
            or f"Видео от {message.date:%d.%m.%Y %H:%M}"
    )[:256]

    url = video_url(message.from_user.id, video.file_unique_id)
    await message.answer("Видео получено. Распознаю текст.")

    try:
        lines = await recognize_video(bot, http, video, ocr_url)

        if not lines:
            await message.answer("В видео не удалось распознать текст.")
            return

        response = await http.put(
            f"{url}/subtitles",
            json={"lines": lines, "title": title},
        )
        response.raise_for_status()

    except Exception:
        logger.exception("Ошибка обработки видео %s", video.file_unique_id)
        await message.answer(
            "Не удалось обработать видео. Попробуй отправить его ещё раз."
        )
        return

    await message.answer(f"Видео «{title}» готово. Выбери его в /videos.")


@router.message(F.text)
async def handle_question(
        message: Message,
        http: httpx.AsyncClient,
        selection: Redis,
):
    """Запрашивает у backend ответ по видео и отправляет его пользователю.

    При ответе на сообщение с видео берёт ID из вложения. В остальных
    случаях читает выбор из Redis. На время запроса показывает «Думаю»,
    затем пытается удалить статус и отправляет ответ частями по 2000 символов.

    Args:
        message: Текстовое сообщение с вопросом.
        http: HTTP-клиент для запроса к маршруту вопросов.
        selection: Клиент Redis с выбором активного видео пользователя.
    """
    user_id = message.from_user.id
    original = message.reply_to_message

    try:
        if original and original.video:
            video_id = original.video.file_unique_id
        else:
            video_id = await selection.get(video_menu.active_key(user_id))

    except RedisError:
        logger.exception("Не удалось прочитать выбор пользователя %s", user_id)
        await message.answer("Не удалось прочитать выбор. Попробуй позже.")
        return

    if not video_id:
        await message.answer("Сначала выбери видео командой /videos.")
        return

    question = message.text.strip()
    if not 1 <= len(question) <= 4000:
        await message.answer("Введи вопрос длиной от 1 до 4000 символов.")
        return
    status = await message.answer("Думаю")

    try:
        response = await http.post(
            f"{video_url(user_id, video_id)}/questions",
            json={"question": question},
        )

        if response.status_code == 404:
            answer = "Видео недоступно. Выбери другое через /videos."
        else:
            response.raise_for_status()
            answer = response.json()["answer"]

    except (httpx.HTTPError, ValueError, KeyError):
        logger.exception("Не удалось получить ответ по видео %s", video_id)
        answer = "Сервис ответов временно недоступен. Попробуй позже."

    finally:
        try:
            await status.delete()
        except TelegramAPIError:
            logger.warning("Не удалось удалить статус", exc_info=True)

    for offset in range(0, len(answer), 2000):
        await message.answer(answer[offset:offset + 2000])


async def main():
    """Настраивает клиентов приложения и запускает получение обновлений Telegram.

    Сначала подключает обработчики меню и YouTube, затем общий обработчик
    текста. Передаёт клиент Redis, HTTP-клиент и адреса backend обработчикам
    через диспетчер aiogram. При выходе закрывает клиентов.

    Raises:
        KeyError: В окружении отсутствует BOT_TOKEN.
    """
    logging.basicConfig(level=logging.INFO)

    token = os.environ["BOT_TOKEN"]
    ocr_url = os.getenv("OCR_URL", f"{RAG_API_URL}/recognize")
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

    dispatcher = Dispatcher()
    dispatcher.include_router(video_menu.router)
    dispatcher.include_router(youtube_router)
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