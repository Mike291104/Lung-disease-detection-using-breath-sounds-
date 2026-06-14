"""Local medical knowledge retrieval with optional OpenAI embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Iterable, Optional, Union

from .config import RAGConfig
from .schemas import EvidenceChunk


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9-]+")


def load_knowledge_base(path: Union[str, Path]) -> list[EvidenceChunk]:
    kb_path = Path(path)
    with kb_path.open("r", encoding="utf-8") as handle:
        raw_chunks = json.load(handle)

    chunks = []
    for item in raw_chunks:
        chunks.append(
            EvidenceChunk(
                disease=item["disease"],
                source_title=item["source_title"],
                source_url=item["source_url"],
                source_type=item.get("source_type", "curated-summary"),
                text=item["text"],
                chunk_id=item.get("chunk_id", _chunk_id(item["disease"], item["text"])),
            )
        )
    return chunks


class EvidenceRetriever:
    """Retrieve relevant evidence from the local curated knowledge base."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        chunks: Optional[list[EvidenceChunk]] = None,
    ):
        self.config = config or RAGConfig()
        self.chunks = chunks if chunks is not None else load_knowledge_base(self.config.knowledge_base_path)
        self.last_mode = "lexical"

    def search(
        self,
        query: str,
        predicted_disease: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> list[EvidenceChunk]:
        top_k = top_k or self.config.top_k
        if self.config.use_openai_embeddings and os.getenv("OPENAI_API_KEY"):
            try:
                return self._embedding_search(query, predicted_disease, top_k)
            except Exception:
                self.last_mode = "lexical-fallback"
        return self._lexical_search(query, predicted_disease, top_k)

    def _lexical_search(
        self,
        query: str,
        predicted_disease: Optional[str],
        top_k: int,
    ) -> list[EvidenceChunk]:
        self.last_mode = "lexical"
        query_tokens = _tokens(query)
        scored = []
        for chunk in self.chunks:
            chunk_tokens = _tokens(chunk.text + " " + chunk.disease + " " + chunk.source_title)
            overlap = len(query_tokens & chunk_tokens)
            denominator = math.sqrt(max(len(query_tokens), 1) * max(len(chunk_tokens), 1))
            score = overlap / denominator
            if predicted_disease and chunk.disease.lower() == predicted_disease.lower():
                score += 0.25
            scored.append(_with_score(chunk, score))
        return sorted(scored, key=lambda item: item.similarity_score, reverse=True)[:top_k]

    def _embedding_search(
        self,
        query: str,
        predicted_disease: Optional[str],
        top_k: int,
    ) -> list[EvidenceChunk]:
        client = _openai_client()
        cache = EmbeddingCache(self.config.index_cache_path)
        chunk_embeddings = cache.get_or_create_chunk_embeddings(
            client=client,
            model=self.config.embedding_model,
            chunks=self.chunks,
        )
        query_embedding = _embed_texts(client, self.config.embedding_model, [query])[0]

        scored = []
        for chunk in self.chunks:
            embedding = chunk_embeddings[chunk.chunk_id]
            score = _cosine_similarity(query_embedding, embedding)
            if predicted_disease and chunk.disease.lower() == predicted_disease.lower():
                score += 0.05
            scored.append(_with_score(chunk, score))

        self.last_mode = f"openai:{self.config.embedding_model}"
        return sorted(scored, key=lambda item: item.similarity_score, reverse=True)[:top_k]


class EmbeddingCache:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)

    def get_or_create_chunk_embeddings(self, client, model: str, chunks: list[EvidenceChunk]):
        cache = self._load()
        cache_key = f"model:{model}"
        if cache.get("cache_key") != cache_key:
            cache = {"cache_key": cache_key, "embeddings": {}}

        missing = [chunk for chunk in chunks if chunk.chunk_id not in cache["embeddings"]]
        if missing:
            embeddings = _embed_texts(client, model, [chunk.text for chunk in missing])
            for chunk, embedding in zip(missing, embeddings):
                cache["embeddings"][chunk.chunk_id] = embedding
            self._save(cache)

        return {chunk.chunk_id: cache["embeddings"][chunk.chunk_id] for chunk in chunks}

    def _load(self) -> dict:
        if not self.path.exists():
            return {"embeddings": {}}
        with self.path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _save(self, payload: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)


def build_retrieval_query(prediction, extra_context: str = "") -> str:
    features = prediction.audio_features
    feature_text = " ".join(f"{key}: {value}" for key, value in sorted(features.items()))
    return (
        f"Predicted disease: {prediction.predicted_disease}. "
        f"Confidence: {prediction.confidence:.2f}. "
        f"Audio features: {feature_text}. {extra_context}"
    ).strip()


def _openai_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "openai is required for embedding retrieval. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc
    return OpenAI()


def _embed_texts(client, model: str, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [list(item.embedding) for item in response.data]


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def _cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left_list = list(left)
    right_list = list(right)
    dot = sum(a * b for a, b in zip(left_list, right_list))
    left_norm = math.sqrt(sum(a * a for a in left_list))
    right_norm = math.sqrt(sum(b * b for b in right_list))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _chunk_id(disease: str, text: str) -> str:
    digest = hashlib.sha1(f"{disease}:{text}".encode("utf-8")).hexdigest()[:12]
    return f"{disease.lower()}-{digest}"


def _with_score(chunk: EvidenceChunk, score: float) -> EvidenceChunk:
    return EvidenceChunk(
        disease=chunk.disease,
        source_title=chunk.source_title,
        source_url=chunk.source_url,
        source_type=chunk.source_type,
        text=chunk.text,
        similarity_score=round(float(score), 5),
        chunk_id=chunk.chunk_id,
    )
