from functools import lru_cache

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from openai import OpenAI

from app.config import get_settings
from app.schemas import Source


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        embedding_function = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
        self.collection = client.get_or_create_collection(
            name="legal_chunks", embedding_function=embedding_function, metadata={"hnsw:space": "cosine"},
        )

    def add(self, document_id: str, filename: str, chunks: list[str]) -> None:
        self.collection.add(
            ids=[f"{document_id}:{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"document_id": document_id, "filename": filename, "chunk_index": i} for i in range(len(chunks))],
        )

    def search(self, query: str, limit: int, document_id: str | None = None) -> list[Source]:
        where = {"document_id": document_id} if document_id else None
        available = self.collection.count() if not where else len(self.collection.get(where=where)["ids"])
        if not available:
            return []
        result = self.collection.query(query_texts=[query], n_results=min(limit, available), where=where)
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            Source(
                document_id=item_meta["document_id"], filename=item_meta["filename"],
                chunk_index=int(item_meta["chunk_index"]), text=item_text, distance=float(item_distance),
            )
            for item_text, item_meta, item_distance in zip(documents, metadatas, distances)
        ]

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()


def _extractive_answer(sources: list[Source]) -> str:
    if not sources:
        return "I could not find relevant content in the indexed documents."
    passages = "\n\n".join(f"[{i}] {source.text}" for i, source in enumerate(sources, 1))
    return f"Relevant passages:\n\n{passages}"


def generate_answer(question: str, sources: list[Source]) -> tuple[str, bool]:
    settings = get_settings()
    if not settings.llm_api_key:
        return _extractive_answer(sources), False
    context = "\n\n".join(f"[{i}] {item.text}" for i, item in enumerate(sources, 1))
    prompt = f"""You are LexiAI, an informational legal document assistant. Answer only from the supplied context. Do not give legal advice. If the answer is not present, say so. Cite every factual statement using [source number].

Context:
{context}

Question: {question}"""
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        messages=[{"role": "system", "content": "Be accurate, concise, and source-grounded."}, {"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or "No answer generated.", True


def generate_summary(sources: list[Source]) -> tuple[str, bool]:
    return generate_answer("Summarize the most important legal terms, obligations, dates, and risks.", sources)
