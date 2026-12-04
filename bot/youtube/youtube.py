# Импортирует видео YouTube по ссылке, используя доступные субтитры или OCR кадров.

import asyncio
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import httpx
from aiogram import Router
from aiogram.enums import ChatType
from aiogram.types import Message
from yt_dlp import YoutubeDL
from yt_dlp.networking import Request
from yt_dlp.networking.exceptions import RequestError
from yt_dlp.utils import DownloadError


router = Router()
logger = logging.getLogger(__name__)

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
}

VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")


class LiveVideoError(Exception):
    pass


def youtube_link(message: Message):
    """Распознаёт отдельную ссылку YouTube в личном сообщении.

    Поддерживает ссылки watch, youtu.be, shorts, embed и live, в том числе
    без схемы. Ссылку на известный домен без корректного ID передаёт
    обработчику с пустым yt_id, чтобы тот мог подсказать нужный формат.

    Args:
        message: Сообщение Telegram, проверяемое фильтром aiogram.

    Returns:
        False, если фильтр пропускает сообщение. Для ссылки YouTube —
        словарь с полем yt_id, передаваемый обработчику.
    """
    if message.chat.type != ChatType.PRIVATE or not message.text:
        return False

    text = message.text.strip()
    if any(char.isspace() for char in text):
        return False

    try:
        url = urlsplit(text if "://" in text else f"https://{text}")
        host = url.hostname
    except ValueError:
        return False

    if url.scheme not in {"http", "https"} or host not in YOUTUBE_HOSTS:
        return False

    parts = url.path.strip("/").split("/")
    video_id = ""

    if host == "youtu.be" and len(parts) == 1:
        video_id = parts[0]
    elif parts == ["watch"]:
        video_id = parse_qs(url.query).get("v", [""])[0]
    elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
        video_id = parts[1]

    # Если это ссылка на канал или плейлист, обработчик объяснит,
    # что нужна ссылка на отдельное видео.
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        video_id = ""

    return {"yt_id": video_id}


def language_rank(code: str):
    """Возвращает ключ сортировки дорожек с приоритетом русского и английского."""
    language = code.lower().split("-")[0]
    return ({"ru": 0, "en": 1}.get(language, 2), code)


def caption_lines(payload: dict) -> list[dict]:
    """Преобразует события дорожки YouTube JSON3 в строки субтитров.

    Склеивает сегменты каждого события, нормализует пробелы и переводит
    миллисекунды в секунды. Пропускает события без начала или текста.
    Если длительность отсутствует или отрицательна, конец совпадает с началом.

    Args:
        payload: Декодированный JSON дорожки с массивом events.

    Returns:
        Список строк с полями text, start и end в порядке событий дорожки.
    """
    lines = []

    for event in payload.get("events", []):
        if "tStartMs" not in event:
            continue

        text = "".join(
            segment.get("utf8", "")
            for segment in event.get("segs", [])
        )
        text = " ".join(text.split())

        if not text:
            continue

        start = event["tStartMs"] / 1000
        duration = max(0, event.get("dDurationMs", 0)) / 1000

        lines.append({
            "text": text,
            "start": start,
            "end": start + duration,
        })

    return lines


def read_captions(url: str) -> tuple[str, list[dict]]:
    """Получает название ролика и первую пригодную дорожку субтитров.

    Сначала проверяет авторские дорожки, затем автоматические. В каждой
    группе применяет language_rank. Рассматривает исходные дорожки JSON3,
    пропуская чат трансляции и варианты машинного перевода. При ошибке
    чтения отдельной дорожки переходит к следующей.

    Args:
        url: Ссылка на отдельное видео YouTube.

    Returns:
        Пара из названия видео и списка строк с таймкодами. Если подходящей
        дорожки нет, список пуст и вызывающий код может перейти к OCR.

    Raises:
        LiveVideoError: Трансляция идёт сейчас или запланирована на будущее.
        DownloadError: yt-dlp не смог получить метаданные ролика.
    """
    options = {
        "quiet": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "ignore_no_formats_error": True,
    }

    with YoutubeDL(options) as ydl:
        # На этом этапе получаем метаданные и адреса дорожек.
        # Сам видеофайл для чтения субтитров скачивать не требуется.
        info = ydl.extract_info(url, download=False, process=False)

        if info.get("live_status") in {"is_live", "is_upcoming"}:
            raise LiveVideoError

        title = (info.get("title") or info["id"])[:256]

        for field in ("subtitles", "automatic_captions"):
            tracks = info.get(field) or {}

            for language in sorted(tracks, key=language_rank):
                if language == "live_chat":
                    continue

                for track in tracks[language]:
                    if track.get("ext") != "json3":
                        continue

                    track_url = track["url"]

                    # YouTube также предлагает машинный перевод одной
                    # дорожки на множество языков. Берём исходные дорожки.
                    if "tlang" in parse_qs(urlsplit(track_url).query):
                        continue

                    headers = {
                        **(info.get("http_headers") or {}),
                        **(track.get("http_headers") or {}),
                    }

                    try:
                        request = Request(track_url, headers=headers)
                        with ydl.urlopen(request) as response:
                            lines = caption_lines(json.load(response))

                    except (RequestError, ValueError):
                        logger.warning(
                            "Не удалось прочитать дорожку YouTube: %s, %s",
                            field,
                            language,
                        )
                        continue

                    if lines:
                        return title, lines

    return title, []


def download_video(url: str, directory: str) -> Path:
    """Скачивает видеопоток для OCR в указанный каталог и возвращает путь к файлу."""
    options = {
        "quiet": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "format": "bv*[ext=mp4][height<=720]/bv*[ext=mp4]/bv*",
        "outtmpl": str(Path(directory) / "video.%(ext)s"),
    }

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info))


@router.message(youtube_link)
async def import_youtube(
    message: Message,
    yt_id: str,
    http: httpx.AsyncClient,
    api_url: str,
    ocr_url: str,
):
    """Импортирует текст YouTube-ролика в каталог пользователя.

    Сначала пытается прочитать дорожку субтитров. Если строк нет, скачивает
    видео во временный каталог и отправляет его на OCR. Полученные строки
    индексирует под ключом yt_<ID>, общим для разных ссылок на один ролик.
    О результате сообщает пользователю в Telegram.

    Args:
        message: Сообщение со ссылкой на ролик.
        yt_id: Идентификатор ролика из фильтра youtube_link.
        http: Асинхронный HTTP-клиент для обращения к backend.
        api_url: Базовый URL API индексации.
        ocr_url: Полный URL маршрута распознавания текста в кадрах.
    """
    if not yt_id:
        await message.answer("Пришли ссылку на отдельное видео YouTube или Shorts.")
        return

    url = f"https://www.youtube.com/watch?v={yt_id}"
    await message.answer("Проверяю субтитры YouTube.")

    try:
        title, lines = await asyncio.to_thread(read_captions, url)

        if not lines:
            await message.answer(
                "Доступной дорожки субтитров нет. Проверяю текст в кадрах."
            )

            with TemporaryDirectory() as directory:
                path = await asyncio.to_thread(download_video, url, directory)

                with path.open("rb") as file:
                    response = await http.post(
                        ocr_url,
                        files={
                            "video": (
                                path.name,
                                file,
                                "application/octet-stream",
                            )
                        },
                    )

                response.raise_for_status()
                lines = response.json()["lines"]

        if not lines:
            await message.answer(
                "В этом ролике не удалось найти субтитры или текст в кадрах."
            )
            return

        # Один и тот же ролик по ссылкам watch, youtu.be и Shorts
        # получает один ID. Коллекцию пользователя определяет ваш API.
        video_id = f"yt_{yt_id}"
        user_id = message.from_user.id

        response = await http.put(
            f"{api_url}/users/{user_id}/videos/{video_id}/subtitles",
            json={"title": title, "lines": lines},
        )
        response.raise_for_status()

    except LiveVideoError:
        await message.answer(
            "Это прямая трансляция. Пришли ссылку на запись после её окончания."
        )
        return

    except DownloadError:
        logger.exception("Не удалось получить видео с YouTube: %s", yt_id)
        await message.answer(
            "Не удалось получить ролик с YouTube. "
            "Проверь, что он общедоступен, или отправь видеофайл."
        )
        return

    except httpx.HTTPError:
        logger.exception("Ошибка OCR или индексации YouTube-видео %s", yt_id)
        await message.answer(
            "Сервису не удалось обработать ролик. Попробуй позже."
        )
        return

    except Exception:
        logger.exception("Ошибка импорта YouTube-видео %s", yt_id)
        await message.answer("Не удалось обработать эту ссылку.")
        return

    await message.answer(f"Видео «{title}» готово. Выбери его в /videos.")