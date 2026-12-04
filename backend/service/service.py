# Координирует индексацию видео, чтение каталога и ответы через Milvus или Chroma.

import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.config import DB_PORT
from backend.db.milvus import VideoVectorStore

from backend.rag import model
from backend.config import DB_HOST, CATALOG_PATH


logger = logging.getLogger(__name__)


def open_catalog() -> sqlite3.Connection:
    """Открывает каталог видео и при необходимости создаёт таблицу videos.

    Для каждой пары «владелец — видео» каталог хранит название,
    активную ревизию индекса и число фрагментов. За закрытие соединения
    отвечает вызывающий код.

    Returns:
        Соединение SQLite с доступом к полям результата по имени.

    Raises:
        OSError: Не удалось создать каталог для файла базы.
        sqlite3.Error: Не удалось открыть базу или подготовить таблицу.
    """
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(CATALOG_PATH)
    db.row_factory = sqlite3.Row
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS videos (
            user_id INTEGER NOT NULL,
            video_id TEXT NOT NULL,
            title TEXT NOT NULL,
            revision TEXT NOT NULL,
            chunks INTEGER NOT NULL,
            PRIMARY KEY (user_id, video_id)
        )
        """
    )
    return db


def get_video_store(user_id: int):
    """Открывает коллекцию RAG-документов указанного пользователя в Milvus."""
    return VideoVectorStore(
        user_id=user_id,
        embeddings=model.get_embeddings(),
        host=DB_HOST,
        port=DB_PORT,
    ).document_store()


def has_local_chroma() -> bool:
    """Проверяет наличие файла chroma.sqlite3 в каталоге локального индекса."""
    return (Path(model.CHROMA_DIR) / "chroma.sqlite3").is_file()


def index_video(key: str, lines: list[dict], title: str | None = None) -> int:
    """Индексирует видео и регистрирует актуальную версию его фрагментов.

    Без DB_HOST передаёт строки в локальную Chroma. Для Milvus вычисляет
    ревизию по модели эмбеддингов и документам. Если ревизия уже активна,
    обновляет название. Новую ревизию публикует в каталоге SQLite только
    после записи документов, затем пытается удалить старые векторы.

    Args:
        key: Ключ в формате «идентификатор пользователя:идентификатор видео».
        lines: Строки субтитров с полями text, start и end.
        title: Название видео в меню пользователя.

    Returns:
        Количество фрагментов подготовленной ревизии.

    Raises:
        ValueError: В режиме Milvus в ключе отсутствует двоеточие
            или идентификатор владельца нельзя преобразовать в число.
        sqlite3.Error: Не удалось прочитать или обновить каталог видео.
    """
    if not DB_HOST:
        return model.index_video(key, lines, title)

    owner, video_id = key.split(":", 1)
    user_id = int(owner)
    docs = model.make_chunks(key, model.clean_lines(lines))

    if not docs:
        return 0

    payload = [
        model.EMBED_MODEL,
        [(doc.page_content, doc.metadata) for doc in docs],
    ]
    revision = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    video_filter = f"video_id == {json.dumps(video_id)}"
    display_title = title or f"Видео {video_id}"

    with closing(open_catalog()) as db, db:
        previous = db.execute(
            "SELECT revision FROM videos WHERE user_id = ? AND video_id = ?",
            (user_id, video_id),
        ).fetchone()

        if previous and previous["revision"] == revision:
            db.execute(
                "UPDATE videos SET title = ? WHERE user_id = ? AND video_id = ?",
                (display_title, user_id, video_id),
            )
            return len(docs)

        backend = get_video_store(user_id)

        # Если предыдущая попытка записи этой ревизии прервалась,
        # удаляем её незавершённые фрагменты перед повтором.
        if backend.col is not None:
            backend.client.delete(
                backend.collection_name,
                filter=f'{video_filter} and revision == "{revision}"',
            )

        for doc in docs:
            doc.metadata["video_id"] = video_id
            doc.metadata["revision"] = revision

        backend.add_documents(docs)

        # Видео появляется в меню после успешной записи фрагментов.
        db.execute(
            """
            INSERT OR REPLACE INTO videos
                (user_id, video_id, title, revision, chunks)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, video_id, display_title, revision, len(docs)),
        )

    # Поиск уже использует новую ревизию, поэтому ошибку очистки
    # можно зарегистрировать отдельно от успешной индексации.
    try:
        backend.client.delete(
            backend.collection_name,
            filter=f'{video_filter} and revision != "{revision}"',
        )
    except Exception:
        logger.exception("Не удалось удалить прежние фрагменты видео %s", key)

    return len(docs)


def list_videos(user_id: int) -> list[dict]:
    """Возвращает каталог видео одного пользователя.

    В режиме Milvus объединяет записи SQLite с видео из существующей
    локальной Chroma. При совпадении идентификатора берёт запись SQLite.

    Args:
        user_id: Идентификатор владельца видео.

    Returns:
        Записи с полями video_id и title, отсортированные по названию,
        затем по идентификатору.

    Raises:
        sqlite3.Error: Не удалось прочитать каталог SQLite в режиме Milvus.
    """
    if not DB_HOST:
        return model.list_videos(user_id)

    videos = {}

    if has_local_chroma():
        for video in model.list_videos(user_id):
            videos[video["video_id"]] = video

    with closing(open_catalog()) as db:
        rows = db.execute(
            "SELECT video_id, title FROM videos WHERE user_id = ?",
            (user_id,),
        )
        for row in rows:
            videos[row["video_id"]] = dict(row)

    return sorted(
        videos.values(),
        key=lambda item: (item["title"].casefold(), item["video_id"]),
    )


def ask(key: str, question: str) -> dict:
    """Находит источники по выбранному видео и получает по ним ответ модели.

    В Milvus ограничивает поиск коллекцией пользователя, идентификатором
    видео и активной ревизией из SQLite. Если видео отсутствует в каталоге,
    проверяет локальную Chroma при наличии её файла.

    Args:
        key: Составной ключ в формате «пользователь:видео».
        question: Вопрос пользователя для поиска и генерации ответа.

    Returns:
        Словарь с полями answer и sources. Если фрагменты отсутствуют,
        список sources будет пустым.

    Raises:
        ValueError: В режиме Milvus ключ нельзя разделить по двоеточию
            или идентификатор пользователя нельзя преобразовать в число.
        sqlite3.Error: Не удалось прочитать ревизию видео из каталога.
    """
    if not DB_HOST:
        return model.ask(key, question)

    owner, video_id = key.split(":", 1)
    user_id = int(owner)

    with closing(open_catalog()) as db:
        row = db.execute(
            "SELECT revision FROM videos WHERE user_id = ? AND video_id = ?",
            (user_id, video_id),
        ).fetchone()

    if row is None:
        if has_local_chroma():
            return model.ask(key, question)
        return model.answer_from_docs([], question)

    revision = row["revision"]
    expression = (
        f"video_id == {json.dumps(video_id)} "
        f'and revision == "{revision}"'
    )

    docs = get_video_store(user_id).similarity_search(
        question,
        k=model.TOP_K,
        expr=expression,
        ranker_type="rrf",
    )

    return model.answer_from_docs(docs, question)