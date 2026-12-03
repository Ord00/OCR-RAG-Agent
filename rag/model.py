from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cuda")
LLM_MODEL = os.getenv("LLM_MODEL", "ollama:qwen3.5:9b")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")

CHUNK_SECONDS = float(os.getenv("CHUNK_SECONDS", "40"))
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "800"))
OVERLAP_LINES = int(os.getenv("OVERLAP_LINES", "1"))
TOP_K = int(os.getenv("TOP_K", "5"))


def _ts(sec: float) -> str:
    sec = int(sec)
    hours, remainder = divmod(sec, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def clean_lines(lines: list[dict]) -> list[dict]:
    """Убирает пустые строки и объединяет соседние OCR-дубликаты."""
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
    """Группирует строки и сохраняет таймкод каждой строки для ответа LLM."""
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
            f"[{_ts(line['start'])}] {line['text']}" for line in group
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
    from langchain_huggingface import HuggingFaceEmbeddings

    model_kwargs = {"device": EMBED_DEVICE}

    if EMBED_DEVICE.startswith("cuda"):
        import torch

        model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )


@lru_cache(maxsize=1)
def get_store() -> Chroma:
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
    """
    Индексирует одно видео. API передаёт ключ в формате user_id:video_id.
    Вызов index_video(video_id, lines) из example.py также поддерживается.
    """
    docs = make_chunks(video_id, clean_lines(lines))
    if docs and title:
        docs[0].metadata["title"] = title

    store = get_store()
    old_ids = set(store.get(where={"video_id": video_id}, include=[])["ids"])
    new_ids = [f"{video_id}:{doc.metadata['chunk']}" for doc in docs]

    # Chroma обновляет документы с существующими ID. Старые лишние
    # фрагменты удаляем после записи нового набора.
    if docs:
        store.add_documents(docs, ids=new_ids)

    stale_ids = old_ids.difference(new_ids)
    if stale_ids:
        store.delete(ids=list(stale_ids))

    return len(docs)


def list_videos(user_id: int) -> list[dict[str, str]]:
    """Возвращает по одной записи на каждое видео пользователя."""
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
                videos.append(
                    {
                        "video_id": video_id,
                        "title": row.get("title") or f"Видео {video_id}",
                    }
                )

        if len(rows) < batch_size:
            break

        offset += len(rows)

    return sorted(videos, key=lambda item: (item["title"].casefold(), item["video_id"]))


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
            model=LLM_MODEL.split(":", 1)[1],
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.getenv(
                "QWEN_BASE_URL",
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            ),
            temperature=0.1,
        )

    return init_chat_model(LLM_MODEL, temperature=0.1)


def ask(video_id: str, question: str, k: int = TOP_K) -> dict:
    docs = get_store().similarity_search(
        question,
        k=k,
        filter={"video_id": video_id},
    )

    if not docs:
        return {"answer": "Это видео ещё не проиндексировано.", "sources": []}

    docs.sort(key=lambda doc: doc.metadata["start"])
    context = "\n\n".join(
        doc.metadata.get("timed_text", doc.page_content) for doc in docs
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
