from src.ingest import _get_collection


def retrieve(question: str, top_k: int = 3) -> list[dict]:
    """Return top_k relevant chunks for a question."""
    collection = _get_collection()
    results = collection.query(query_texts=[question], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    return [
        {"text": doc, "source": meta.get("source", "?"), "chunk_index": meta.get("chunk_index", -1)}
        for doc, meta in zip(docs, metas)
    ]