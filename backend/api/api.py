# Определяет HTTP-маршруты для индексации субтитров, списка видео и вопросов по видео.
# Также подключает маршрут распознавания текста из загруженного видеофайла.

import logging
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel, Field, StringConstraints, model_validator

from backend.service import service

from backend.ocr.recognize import router as ocr_router


app = FastAPI(title="OCR-RAG service")
app.include_router(ocr_router)

logger = logging.getLogger(__name__)
model_lock = Lock()

UserId = Annotated[int, Path(gt=0)]
VideoId = Annotated[
    str,
    Path(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9_-]+$"),
]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Subtitle(BaseModel):
    start: Seconds
    end: Seconds
    text: str

    @model_validator(mode="after")
    def check_interval(self):
        """Проверяет, что конец субтитра не предшествует его началу."""
        if self.end < self.start:
            raise ValueError("Конец субтитра раньше начала")
        return self


class IndexRequest(BaseModel):
    lines: list[Subtitle] = Field(min_length=1)
    title: str | None = Field(default=None, max_length=256)


class IndexResponse(BaseModel):
    chunks: int


class VideoItem(BaseModel):
    video_id: str
    title: str


class QuestionRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=4000,
        ),
    ]


class Source(BaseModel):
    start: float
    end: float
    text: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.put(
    "/users/{user_id}/videos/{video_id}/subtitles",
    response_model=IndexResponse,
)
def index_subtitles(user_id: UserId, video_id: VideoId, body: IndexRequest):
    """Индексирует субтитры видео для указанного пользователя.

    Отбрасывает строки из одних пробелов. Остальные строки передаёт
    сервису под ключом, объединяющим идентификаторы владельца и видео.

    Args:
        user_id: Идентификатор владельца видео.
        video_id: Идентификатор видео в каталоге владельца.
        body: Строки субтитров с таймкодами и необязательное название видео.

    Returns:
        IndexResponse с количеством фрагментов, полученных при индексации.

    Raises:
        HTTPException: Код 422, если все строки пустые, или 503 при сбое
            индексации.
    """
    lines = [line.model_dump() for line in body.lines if line.text.strip()]

    if not lines:
        raise HTTPException(422, "В субтитрах нет текста.")

    try:
        with model_lock:
            chunks = service.index_video(
                key=f"{user_id}:{video_id}",
                lines=lines,
                title=body.title,
            )
    except Exception as exc:
        logger.exception("Ошибка индексации %s:%s", user_id, video_id)
        raise HTTPException(503, "Не удалось проиндексировать видео.") from exc

    return IndexResponse(chunks=chunks)


@app.get(
    "/users/{user_id}/videos",
    response_model=list[VideoItem],
)
def get_user_videos(user_id: UserId):
    """Возвращает список видео пользователя или HTTP 503 при ошибке чтения."""
    try:
        with model_lock:
            return service.list_videos(user_id)
    except Exception as exc:
        logger.exception("Ошибка чтения списка пользователя %s", user_id)
        raise HTTPException(503, "Список видео временно недоступен.") from exc


@app.post(
    "/users/{user_id}/videos/{video_id}/questions",
    response_model=AnswerResponse,
)
def ask_question(user_id: UserId, video_id: VideoId, body: QuestionRequest):
    """Возвращает ответ с источниками, HTTP 404 без источников или 503 при сбое."""
    try:
        with model_lock:
            result = service.ask(
                key=f"{user_id}:{video_id}",
                question=body.question,
            )
    except Exception as exc:
        logger.exception("Ошибка ответа по %s:%s", user_id, video_id)
        raise HTTPException(503, "Сервис ответов временно недоступен.") from exc

    if not result["sources"]:
        raise HTTPException(404, "Это видео ещё не проиндексировано.")

    return result