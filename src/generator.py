import os
from openai import OpenAI
from dotenv import load_dotenv

from src.prompts import QA_SYSTEM_PROMPT, QA_TEMPLATE

load_dotenv()


def _get_client():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key or key == "your_key_here":
            raise ValueError("GROQ_API_KEY is missing in .env")
        return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1"), os.getenv(
            "GROQ_MODEL", "openai/gpt-oss-120b"
        )
    raise ValueError(f"Unsupported provider: {provider}")


def answer_question(question: str, chunks: list[dict]) -> str:
    """Answer a question using the retrieved chunks."""
    if not chunks:
        return "I couldn't find that in the document."

    context = "\n\n".join(
        f'[source: {c["source"]}, chunk {c["chunk_index"]}]\n{c["text"]}' for c in chunks
    )
    prompt = QA_TEMPLATE.format(context=context, question=question)

    client, model = _get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content
def transcribe_audio(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    """Transcribe audio using Groq's Whisper API."""
    client, _ = _get_client()
    transcript = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model="whisper-large-v3-turbo",
    )
    return transcript.text
