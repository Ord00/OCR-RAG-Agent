# Показывает каталог видео в Telegram и сохраняет выбор пользователя в Redis.

import hashlib

import httpx
from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from redis.asyncio import Redis
from redis.exceptions import RedisError

from config import PAGE_SIZE

router = Router()


def active_key(user_id: int) -> str:
    """Возвращает ключ Redis, в котором хранится ID выбранного пользователем видео."""
    return f"ocr-rag:active:{user_id}"


def button_id(video_id: str) -> str:
    """Сокращает ID видео до 32 шестнадцатеричных символов для кнопки Telegram."""
    # callback_data Telegram ограничена 64 байтами.
    return hashlib.sha256(video_id.encode()).hexdigest()[:32]


async def fetch_videos(
    http: httpx.AsyncClient,
    api_url: str,
    user_id: int,
) -> list[dict]:
    """Запрашивает каталог пользователя и возвращает записи из JSON-ответа API."""
    response = await http.get(f"{api_url}/users/{user_id}/videos")
    response.raise_for_status()
    return response.json()


def menu(videos: list[dict], page: int) -> InlineKeyboardMarkup:
    """Строит клавиатуру для одной страницы каталога.

    Ограничивает номер страницы доступным диапазоном. Нумерация видео
    продолжается между страницами. Стрелки появляются только для тех
    направлений, в которых есть соседняя страница.

    Args:
        videos: Полный список записей с полями video_id и title.
        page: Запрошенный номер страницы, начиная с нуля.

    Returns:
        Inline-клавиатура Telegram с кнопками выбора и навигации.

    Raises:
        KeyError: У отображаемой записи отсутствует video_id или title.
    """
    last_page = (len(videos) - 1) // PAGE_SIZE
    page = max(0, min(page, last_page))
    start = page * PAGE_SIZE
    rows = []

    for position, video in enumerate(videos[start:start + PAGE_SIZE], start + 1):
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{position}. {video['title'][:54]}",
                    callback_data=f"pick:{button_id(video['video_id'])}",
                )
            ]
        )

    navigation = []
    if page > 0:
        navigation.append(
            InlineKeyboardButton(text="←", callback_data=f"page:{page - 1}")
        )
    if page < last_page:
        navigation.append(
            InlineKeyboardButton(text="→", callback_data=f"page:{page + 1}")
        )
    if navigation:
        rows.append(navigation)

    return InlineKeyboardMarkup(inline_keyboard=rows)


@router.message(Command("videos"), F.chat.type == ChatType.PRIVATE)
async def show_videos(message: Message, http: httpx.AsyncClient, api_url: str):
    """Показывает первую страницу каталога либо сообщает о пустом списке или сбое API."""
    try:
        videos = await fetch_videos(http, api_url, message.from_user.id)
    except httpx.HTTPError:
        await message.answer("Список временно недоступен. Попробуй /videos позже.")
        return

    if not videos:
        await message.answer("Пока нет обработанных видео. Отправь первое видео в чат.")
        return

    await message.answer("Выбери видео для вопросов:", reply_markup=menu(videos, 0))


@router.callback_query(F.data.regexp(r"^(page:[0-9]{1,9}|pick:[a-f0-9]{32})$"))
async def choose_video(
    callback: CallbackQuery,
    http: httpx.AsyncClient,
    api_url: str,
    selection: Redis,
):
    """Обрабатывает нажатие кнопки выбора видео или перехода между страницами.

    Повторно запрашивает каталог владельца, поскольку список мог измениться
    после показа меню. Для page обновляет клавиатуру, для pick сопоставляет
    хеш кнопки с записью каталога и сохраняет полный ID видео в Redis.

    Args:
        callback: Нажатие на кнопку меню Telegram.
        http: Клиент для получения актуального списка видео.
        api_url: Базовый URL backend.
        selection: Клиент Redis для записи активного видео пользователя.
    """
    message = callback.message
    await callback.answer()

    if not isinstance(message, Message) or message.chat.type != ChatType.PRIVATE:
        return

    user_id = callback.from_user.id
    action, value = callback.data.split(":", 1)

    try:
        videos = await fetch_videos(http, api_url, user_id)
    except httpx.HTTPError:
        await message.answer("Список временно недоступен. Попробуй /videos позже.")
        return

    if action == "page" and videos:
        markup = menu(videos, int(value))
        if message.reply_markup != markup:
            await message.edit_reply_markup(reply_markup=markup)
        return

    for video in videos:
        if button_id(video["video_id"]) == value:
            try:
                await selection.set(active_key(user_id), video["video_id"])
            except RedisError:
                await message.answer("Не удалось сохранить выбор. Попробуй позже.")
                return

            await message.answer(f"Выбрано видео «{video['title']}». Напиши вопрос.")
            return

    await message.answer("Список изменился. Открой /videos ещё раз.")