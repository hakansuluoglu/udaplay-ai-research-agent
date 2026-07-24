import hashlib
from pathlib import Path
from typing import Any

import chromadb

from .game_loader import game_record_to_document
from .models import GameRecord, RetrievedDocument, WebKnowledgeRecord


def _stable_web_id(record: WebKnowledgeRecord) -> str:
    normalized = " ".join(record.fact_text.casefold().split())
    material = f"{normalized}|{record.source_url}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class VectorStoreManager:
    """Owns persistent dataset and learned-web Chroma collections."""

    def __init__(self, path: Path, embedding_function: Any):
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.games = self.client.get_or_create_collection(
            name="games",
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        self.web_memory = self.client.get_or_create_collection(
            name="web_memory",
            embedding_function=embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def game_count(self) -> int:
        return self.games.count()

    @property
    def web_memory_count(self) -> int:
        return self.web_memory.count()

    def upsert_games(self, records: list[GameRecord]) -> int:
        if not records:
            return 0
        self.games.upsert(
            ids=[Path(record.source_path).stem for record in records],
            documents=[game_record_to_document(record) for record in records],
            metadatas=[
                {
                    "name": record.name,
                    "platform": record.platform,
                    "genre": record.genre,
                    "publisher": record.publisher,
                    "year_of_release": record.year_of_release,
                    "source": record.source_path,
                    "source_type": "dataset",
                }
                for record in records
            ],
        )
        return len(records)

    def upsert_web_knowledge(self, records: list[WebKnowledgeRecord]) -> int:
        if not records:
            return 0
        self.web_memory.upsert(
            ids=[_stable_web_id(record) for record in records],
            documents=[record.fact_text for record in records],
            metadatas=[
                {
                    "original_question": record.original_question,
                    "source_title": record.source_title,
                    "source": str(record.source_url),
                    "source_type": "web_memory",
                    "accessed_at": record.accessed_at.isoformat(),
                }
                for record in records
            ],
        )
        return len(records)

    def _query_collection(
        self,
        collection: Any,
        collection_name: str,
        query: str,
        n_results: int,
    ) -> list[RetrievedDocument]:
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(
            query_texts=[query],
            n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )
        normalized: list[RetrievedDocument] = []
        for document_id, content, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            distance_value = float(distance)
            source_type = "dataset" if collection_name == "games" else "web_memory"
            normalized.append(
                RetrievedDocument(
                    document_id=document_id,
                    content=content,
                    metadata=metadata,
                    distance=distance_value,
                    similarity=max(0.0, min(1.0, 1.0 - distance_value)),
                    collection_name=collection_name,
                    source_type=source_type,
                    source=str(metadata["source"]),
                )
            )
        return normalized

    def query_internal(
        self, query: str, n_results: int = 4
    ) -> list[RetrievedDocument]:
        results = self._query_collection(self.games, "games", query, n_results)
        results.extend(
            self._query_collection(self.web_memory, "web_memory", query, n_results)
        )
        return sorted(results, key=lambda item: item.distance)[:n_results]

