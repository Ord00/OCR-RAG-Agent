import hashlib
import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from backend.config import DB_PORT
from backend.db.milvus import VideoVectorStore

from backend.rag import model


logger = logging.getLogger(__name__)

# При локальном запуске без DB_HOST используется существующая Chroma.
MILVUS_HOST = os.getenv("DB_HOST")
CATALOG_PATH = Path(os.getenv("VIDEO_CATALOG", "./video_catalog.sqlite3"))


def open_catalog() -> sqlite3.Connection:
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
    return VideoVectorStore(
        user_id=user_id,
        embeddings=model.get_embeddings(),
        host=MILVUS_HOST,
        port=DB_PORT,
    ).document_store()


def has_local_chroma() -> bool:
    return (Path(model.CHROMA_DIR) / "chroma.sqlite3").is_file()


def index_video(key: str, lines: list[dict], title: str | None = None) -> int:
    if not MILVUS_HOST:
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
    if not MILVUS_HOST:
        return model.list_videos(user_id)

    videos = {}

    if has_local_chroma():
        for item in model.list_videos(user_id):
            videos[item["video_id"]] = item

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
    if not MILVUS_HOST:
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