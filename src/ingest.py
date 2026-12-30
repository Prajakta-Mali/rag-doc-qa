import io
import uuid
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None
_CHROMA_DIR = "chroma_db"
_COLLECTION = "docs"


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Extract plain text from an uploaded file (PDF, DOCX, TXT, MD, CSV)."""
    ext = Path(filename).suffix.lower()

    if ext in (".txt", ".md"):
        return file_bytes.decode("utf-8", errors="ignore")

    if ext == ".csv":
        import pandas as pd
        df = pd.read_csv(io.BytesIO(file_bytes))
        return df.to_string(index=False)

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append(f"[Page {i+1}]\n{text}")
        return "\n\n".join(pages)

    if ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paras)

    raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    text = " ".join(text.split())  # normalize whitespace
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if c.strip()]


def _get_collection():
    client = chromadb.PersistentClient(path=_CHROMA_DIR)
    return client.get_or_create_collection(name=_COLLECTION)


def ingest_document(filename: str, text: str) -> int:
    """Chunk, embed, and store a document in Chroma. Returns number of chunks stored."""
    chunks = chunk_text(text)
    if not chunks:
        return 0

    model = _get_model()
    embeddings = model.encode(chunks, convert_to_tensor=False).tolist()

    collection = _get_collection()
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)
def reset_collection():
    """Delete and recreate the collection (clears all stored chunks)."""
    client = chromadb.PersistentClient(path=_CHROMA_DIR)
    try:
        client.delete_collection(name=_COLLECTION)
    except Exception:
        pass
    return client.get_or_create_collection(name=_COLLECTION)    