# Настраивает коллекции Milvus пользователя для хранения и гибридного поиска фрагментов.

import logging

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_milvus.function import BM25BuiltInFunction


logger = logging.getLogger(__name__)

class VideoVectorStore:
    def __init__(
        self,
        user_id: int,
        embeddings: HuggingFaceEmbeddings,
        host: str,
        port: str | int,
    ):
        self.user_id = user_id
        self.collection_name = f"video_chunks_{user_id}"
        self.embeddings = embeddings
        self.connection_args = {"uri": f"http://{host}:{port}"}

    """Создаёт клиент LangChain для выбранной коллекции Milvus.
    Плотные векторы вычисляет модель эмбеддингов. 
    Разреженные векторы для поиска по словам формирует встроенная функция BM25 по полю text.
    """
    def _get_store(
        self,
        drop_old: bool = False,
        collection_name: str | None = None,
    ) -> Milvus:
        bm25 = BM25BuiltInFunction(
            input_field_names="text",
            output_field_names="sparse",
        )

        return Milvus(
            embedding_function=self.embeddings,
            builtin_function=bm25,
            vector_field=["dense", "sparse"],
            collection_name=collection_name or self.collection_name,
            connection_args=self.connection_args,
            consistency_level="Strong",
            auto_id=True,
            drop_old=drop_old,
            index_params=[
                {"metric_type": "IP", "index_type": "AUTOINDEX"},
                {"metric_type": "BM25", "index_type": "AUTOINDEX"},
            ],
        )

    """Открывает коллекцию RAG-документов текущего пользователя."""
    def document_store(self) -> Milvus:
        return self._get_store(
            collection_name=f"rag_videos_{self.user_id}",
        )

    """Записывает исходные OCR-фрагменты в коллекцию пользователя."""
    def add_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "timecode": chunk["timecode"],
                "start_sec": chunk["start_sec"],
                "confidence": chunk["confidence"],
            }
            for chunk in chunks
        ]

        self._get_store().add_texts(texts=texts, metadatas=metadatas)
        logger.info("Добавлено %s фрагментов в %s", len(chunks), self.collection_name)

    """Ищет до k документов в коллекции исходных OCR-фрагментов пользователя."""
    def search(self, question: str, k: int = 3) -> list[Document]:
        return self._get_store().similarity_search(
            question,
            k=k,
            ranker_type="rrf",
        )