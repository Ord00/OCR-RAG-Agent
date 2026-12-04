# Готовит фрагменты субтитров, работает с локальной Chroma и формирует ответы LLM.

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from backend.config import (EMBED_MODEL, EMBED_DEVICE, LLM_MODEL, CHROMA_DIR,
                            CHUNK_SECONDS, CHUNK_CHARS, OVERLAP_LINES, TOP_K)


def _ts(sec: float) -> str:
    """Форматирует позицию в видео как MM:SS или H:MM:SS, отбрасывая доли секунды."""
    sec = int(sec)
    hours, remainder = divmod(sec, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def clean_lines(lines: list[dict]) -> list[dict]:
    """Упорядочивает субтитры и объединяет соседние повторы.

    Нормализует пробелы и пропускает пустой текст. Если сходство соседних
    строк не ниже 0.9, а разрыв между ними не больше двух секунд, объединяет
    интервалы и сохраняет более длинную формулировку.

    Args:
        lines: Строки субтитров с полями start, end и text.

    Returns:
        Очищенные строки в порядке времени начала.

    Raises:
        KeyError: В обрабатываемой строке отсутствует обязательное поле.
        ValueError: Строковое значение времени нельзя преобразовать в число.
    """
    result = []

    for line in sorted(lines, key=lambda item: item["start"]):
        text = re.sub(r"\s+", " ", line["text"]).strip()
        if not text:
            continue

        start = float(line["start"])
        end = float(line["end"])

        if result:
            previous = result[-1]
            similarity = SequenceMatcher(
                None,
                previous["text"].lower(),
                text.lower(),
            ).ratio()

            if similarity >= 0.9 and start - previous["end"] <= 2.0:
                previous["end"] = max(previous["end"], end)

                if len(text) > len(previous["text"]):
                    previous["text"] = text

                continue

        result.append({"start": start, "end": end, "text": text})

    return result


def make_chunks(video_id: str, lines: list[dict]) -> list[Document]:
    """Объединяет последовательные строки субтитров в поисковые документы.

    Группирует строки по ограничениям CHUNK_SECONDS и CHUNK_CHARS.
    Первая строка группы всегда попадает в документ целиком. OVERLAP_LINES
    задаёт число строк, которые могут повториться в следующей группе.
    Текст для поиска хранится в page_content, а строки с таймкодами —
    в метаданных timed_text.

    Args:
        video_id: Ключ видео для метаданных документов.
        lines: Очищенные строки в хронологическом порядке.

    Returns:
        Документы с текстом, номером фрагмента и границами времени.
        Для пустого списка строк возвращается пустой список.

    Raises:
        KeyError: У строки отсутствует поле start, end или text.
    """
    docs = []
    first = 0

    while first < len(lines):
        last = first
        chars = 0

        while last < len(lines):
            chars += len(lines[last]["text"]) + 1
            duration = lines[last]["end"] - lines[first]["start"]

            if last > first and (duration > CHUNK_SECONDS or chars > CHUNK_CHARS):
                break

            last += 1

        group = lines[first:last]
        timed_text = "\n".join(
            f"[{_ts(line['start'])}] {line['text']}"
            for line in group
        )

        docs.append(
            Document(
                page_content=" ".join(line["text"] for line in group),
                metadata={
                    "video_id": video_id,
                    "start": group[0]["start"],
                    "end": group[-1]["end"],
                    "chunk": len(docs),
                    "timed_text": timed_text,
                },
            )
        )

        if last == len(lines):
            break

        first = max(last - OVERLAP_LINES, first + 1)

    return docs


@lru_cache(maxsize=1)
def get_embeddings():
    """Загружает модель для вычисления векторных представлений текста.

    Выбирает устройство из EMBED_DEVICE. Для CUDA запрашивает float16.
    При кодировании нормализует векторы и обрабатывает тексты группами
    по 16. Повторные вызовы используют экземпляр из кеша процесса.

    Returns:
        HuggingFaceEmbeddings для индексации субтитров и поиска по вопросу.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    model_kwargs = {"device": EMBED_DEVICE}

    if EMBED_DEVICE.startswith("cuda"):
        import torch

        model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 16,
        },
    )


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    """Открывает локальную коллекцию subtitles в CHROMA_DIR и кеширует клиент."""
    return Chroma(
        collection_name="subtitles",
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def index_video(
        video_id: str,
        lines: list[dict],
        title: str | None = None,
) -> int:
    """Обновляет индекс субтитров одного видео в локальной Chroma.

    Формирует стабильные идентификаторы из ключа видео и номера фрагмента.
    Записывает название в метаданные первого документа и удаляет старые
    документы, идентификаторы которых отсутствуют в новой версии.

    Args:
        video_id: Ключ видео, включающий идентификатор владельца.
        lines: Строки с текстом и таймкодами.
        title: Название видео для отображения в каталоге.

    Returns:
        Количество документов в обновлённом индексе этого видео.
    """
    docs = make_chunks(video_id, clean_lines(lines))

    if docs and title:
        docs[0].metadata["title"] = title

    store = get_store()
    old_ids = set(store.get(where={"video_id": video_id}, include=[])["ids"])
    new_ids = [f"{video_id}:{doc.metadata['chunk']}" for doc in docs]

    if docs:
        store.add_documents(docs, ids=new_ids)

    stale_ids = old_ids.difference(new_ids)
    if stale_ids:
        store.delete(ids=list(stale_ids))

    return len(docs)


def list_videos(user_id: int) -> list[dict[str, str]]:
    """Собирает каталог пользователя по метаданным первых фрагментов в Chroma.

    Читает записи с номером фрагмента 0 страницами по 256. Отбирает видео
    по префиксу владельца и подставляет идентификатор в название, если
    название отсутствует в метаданных.

    Args:
        user_id: Идентификатор владельца видео.

    Returns:
        Записи с полями video_id и title, отсортированные по названию,
        затем по идентификатору.
    """
    store = get_store()
    prefix = f"{user_id}:"
    videos = []
    offset = 0
    batch_size = 256

    while True:
        batch = store.get(
            where={"chunk": 0},
            include=["metadatas"],
            limit=batch_size,
            offset=offset,
        )
        rows = batch["metadatas"] or []

        for row in rows:
            key = row["video_id"]
            if key.startswith(prefix):
                video_id = key[len(prefix):]
                videos.append({
                    "video_id": video_id,
                    "title": row.get("title") or f"Видео {video_id}",
                })

        if len(rows) < batch_size:
            break

        offset += len(rows)

    return sorted(
        videos,
        key=lambda item: (item["title"].casefold(), item["video_id"]),
    )


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты помощник, который отвечает на вопросы по видео. Ниже даны "
            "фрагменты субтитров. Каждая строка начинается с таймкода момента, "
            "когда она появилась в видео. Субтитры получены через OCR, поэтому "
            "возможны опечатки и обрывки слов.\n\n"
            "Отвечай только на основе фрагментов. Если есть частичный ответ, "
            "дай его. Если ответа нет, напиши: «В субтитрах этого видео нет "
            "информации по этому вопросу».\n"
            "Отвечай на языке вопроса. Пиши только итоговый ответ. "
            "В конце укажи таймкоды строк, на которых основан ответ. "
            "Копируй таймкоды из фрагментов без изменений.\n\n"
            "Фрагменты субтитров:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@lru_cache(maxsize=1)
def get_llm():
    """Создаёт и кеширует клиент языковой модели из настройки LLM_MODEL.

    Для Ollama задаёт размер контекста и отключает режим рассуждения.
    Для префикса qwen создаёт OpenAI-совместимый клиент DashScope.
    Остальные имена передаёт фабрике LangChain.

    Returns:
        Клиент чат-модели для генерации ответа по субтитрам.

    Raises:
        KeyError: Для провайдера qwen отсутствует DASHSCOPE_API_KEY.
    """
    from langchain.chat_models import init_chat_model

    if LLM_MODEL.startswith("ollama:"):
        return init_chat_model(
            LLM_MODEL,
            temperature=0.1,
            num_ctx=4096,
            reasoning=False,
        )

    if LLM_MODEL.startswith("qwen:"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=LLM_MODEL.split(": ", 1)[1] if ": " in LLM_MODEL else LLM_MODEL.split(":", 1)[1],
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.getenv(
                "QWEN_BASE_URL",
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            ),
            temperature=0.1,
        )

    return init_chat_model(LLM_MODEL, temperature=0.1)


def answer_from_docs(docs: list[Document], question: str) -> dict:
    """Формирует ответ по фрагментам, найденным для выбранного видео.

    Сортирует документы по времени и собирает из них контекст для модели.
    При пустой выдаче сразу возвращает сообщение об отсутствии индекса.

    Args:
        docs: Результаты поиска с границами времени в метаданных.
        question: Вопрос пользователя.

    Returns:
        Словарь с текстом ответа в answer и списком переданных модели
        фрагментов в sources. Каждый источник содержит start, end и text.

    Raises:
        KeyError: В метаданных документа отсутствует start или end.
    """
    if not docs:
        return {
            "answer": "Это видео ещё не проиндексировано.",
            "sources": [],
        }

    docs = sorted(docs, key=lambda doc: doc.metadata["start"])

    context = "\n\n".join(
        doc.metadata.get("timed_text", doc.page_content)
        for doc in docs
    )

    chain = PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {
        "answer": answer.strip(),
        "sources": [
            {
                "start": doc.metadata["start"],
                "end": doc.metadata["end"],
                "text": doc.page_content,
            }
            for doc in docs
        ],
    }


def ask(video_id: str, question: str, k: int = TOP_K) -> dict:
    """Находит до k фрагментов выбранного видео в Chroma и формирует по ним ответ."""
    docs = get_store().similarity_search(
        question,
        k=k,
        filter={"video_id": video_id},
    )
    return answer_from_docs(docs, question)