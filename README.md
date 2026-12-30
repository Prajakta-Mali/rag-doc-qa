# 📄 Document Q&A (RAG)

Upload a document (PDF, DOCX, TXT, MD, CSV) and ask questions — answers are grounded in your document with citations.

## Features
- Multi-format document ingestion (PDF / DOCX / TXT / MD / CSV)
- Chunking + embeddings (`sentence-transformers`) + Chroma vector store
- Retrieval-augmented answers via Groq LLM with source citations
- Typed or voice input (mic → Whisper transcription)
- Chat history with per-answer source snippets

## Architecture

```
Upload → Extract text → Chunk (500 chars, 50 overlap) → Embed → Chroma
Question → Embed → Retrieve top-k → Prompt with context → LLM → Answer + citations
```

## Tech stack
- **Python**, **Streamlit** (UI)
- **Groq / OpenAI-compatible API** (LLM + Whisper transcription)
- **sentence-transformers** (`all-MiniLM-L6-v2`) for embeddings
- **ChromaDB** (local persistent vector store)
- **pypdf**, **python-docx**, **pandas** for document parsing
- **streamlit-mic-recorder** for voice input

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Create a `.env` file with:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_real_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

## How it works
1. Upload a document → text is extracted
2. Click **Index this document** → text is chunked, embedded, stored in Chroma
3. Ask a question by typing or voice
4. Relevant chunks are retrieved → LLM answers using only those chunks with `[source: filename, chunk N]` citations

## Evaluation / grounding
- Answers are constrained to retrieved context
- If the answer isn't in the document, the app responds: *"I couldn't find that in the document."*
