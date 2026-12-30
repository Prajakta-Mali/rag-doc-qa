import os
import streamlit as st
from dotenv import load_dotenv

from src.ingest import extract_text, ingest_document, reset_collection
from src.retriever import retrieve
from src.generator import answer_question, transcribe_audio

load_dotenv()

st.set_page_config(page_title="Doc Q&A (RAG)", page_icon="📄", layout="wide")

# ---------- Safe single-line CSS ----------
st.markdown(
    "<style>"
    "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');"
    "*{font-family:'Inter',sans-serif;}"
    ".stApp{background:radial-gradient(1200px 500px at 10% -10%,#ede9fe 0%,transparent 55%),"
    "radial-gradient(1000px 500px at 100% 0%,#dbeafe 0%,transparent 50%),#f5f6fb;}"
    ".block-container{padding-top:1.5rem;max-width:1080px;}"
    "h1{font-weight:800;letter-spacing:-1px;}"
    "div[data-testid='stSidebar']{background:#ffffff;border-right:1px solid #e8e9f3;}"
    "div[data-testid='stSidebar'] h1, div[data-testid='stSidebar'] h2, div[data-testid='stSidebar'] h3{font-size:1rem;}"
    ".stButton>button[kind='primary']{background:linear-gradient(135deg,#6d5efc,#8b5cf6);"
    "border:none;color:#fff;border-radius:12px;font-weight:600;padding:0.55rem 1.2rem;"
    "box-shadow:0 6px 16px rgba(109,94,252,.28);transition:all .15s ease;}"
    ".stButton>button[kind='primary']:hover{transform:translateY(-1px);"
    "box-shadow:0 10px 22px rgba(109,94,252,.38);background:linear-gradient(135deg,#5b4bf0,#7c3aed);}"
    ".stButton>button{border-radius:12px;font-weight:600;}"
    "div[data-testid='stFileUploader'] section{border-radius:14px;}"
    "div[data-testid='stVerticalBlockBorderWrapper']{border-radius:16px !important;"
    "border:1px solid #e8e9f3 !important;background:rgba(255,255,255,.82) !important;"
    "box-shadow:0 4px 18px rgba(17,24,39,.05);backdrop-filter:blur(6px);}"
    ".stTextInput input{border-radius:12px !important;border:1px solid #dcdfec !important;"
    "padding:0.65rem 0.9rem !important;background:#fff !important;}"
    ".stTextInput input:focus{border-color:#6d5efc !important;box-shadow:0 0 0 3px rgba(109,94,252,.15) !important;}"
    "div[data-testid='stChatMessage']{background:#ffffff;border:1px solid #e8e9f3;"
    "border-radius:16px;padding:14px 16px;margin-bottom:10px;box-shadow:0 3px 12px rgba(17,24,39,.04);}"
    "div[data-testid='stChatMessage']:has(div[data-testid='chatAvatarIcon-user']){"
    "background:linear-gradient(135deg,#f3f0ff,#ece9ff);border-color:#ddd6fe;}"
    ".stExpander{border:1px solid #e8e9f3 !important;border-radius:12px !important;background:#fff !important;}"
    ".hero-wrap{background:linear-gradient(135deg,#6d5efc 0%,#8b5cf6 55%,#a855f7 100%);"
    "border-radius:22px;padding:26px 30px;color:#fff;margin-bottom:18px;"
    "box-shadow:0 14px 34px rgba(109,94,252,.32);}"
    ".hero-title{font-size:1.9rem;font-weight:800;letter-spacing:-.6px;margin:0;}"
    ".hero-sub{opacity:.92;margin-top:6px;font-size:.98rem;}"
    ".pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.78rem;"
    "font-weight:600;background:#eef0ff;color:#4f46e5;margin-right:6px;}"
    ".pill-green{background:#dcfce7;color:#15803d;}"
    ".pill-red{background:#fee2e2;color:#b91c1c;}"
    ".src-card{background:#f8f9ff;border:1px solid #e6e8f7;border-radius:12px;"
    "padding:10px 12px;margin:8px 0;font-size:.88rem;color:#374151;white-space:pre-wrap;}"
    ".src-head{font-weight:700;color:#4f46e5;font-size:.85rem;margin-bottom:4px;}"
    "</style>",
    unsafe_allow_html=True,
)

# ---------- Hero ----------
st.html(
    '<div class="hero-wrap">'
    '<div class="hero-title">📄 Document Q&A</div>'
    '<div class="hero-sub">Upload a PDF, DOCX, TXT, MD or CSV — then ask questions by typing or voice. '
    'Every answer is grounded with citations from your document.</div>'
    '</div>'
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    provider = os.getenv("LLM_PROVIDER", "groq")
    key_ok = bool(os.getenv("GROQ_API_KEY")) and os.getenv("GROQ_API_KEY") != "your_key_here"

    st.markdown(
        f'<span class="pill">Provider: {provider}</span>'
        f'<span class="pill {"pill-green" if key_ok else "pill-red"}">'
        f'API key {"loaded" if key_ok else "missing"}</span>',
        unsafe_allow_html=True,
    )

    st.write("")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 6, 3)

    st.divider()
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["question_text"] = ""
        st.rerun()

    st.divider()
    st.caption("Built with Streamlit · Groq · sentence-transformers · Chroma")

# ---------- 1. Upload ----------
st.subheader("1 · Upload & index a document")

with st.container(border=True):
    uploaded = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt", "md", "csv"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        file_bytes = uploaded.read()

        with st.spinner("Extracting text..."):
            try:
                text = extract_text(uploaded.name, file_bytes)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
                text = ""

        if text:
            st.success(f"Extracted **{len(text):,}** characters from **{uploaded.name}**.")

            if st.button("Index this document", type="primary"):
                with st.spinner("Chunking · embedding · storing..."):
                    reset_collection()
                    n_chunks = ingest_document(uploaded.name, text)
                st.session_state["indexed"] = uploaded.name
                st.session_state["messages"] = []
                st.session_state["question_text"] = ""
                st.success(f"Indexed **{n_chunks}** chunks — ask a question below.")
                st.rerun()

            with st.expander("Preview extracted text"):
                st.text(text[:3000] + ("\n\n... (truncated)" if len(text) > 3000 else ""))

# ---------- 2. Q&A ----------
if st.session_state.get("indexed"):
    st.subheader("2 · Ask a question")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "question_text" not in st.session_state:
        st.session_state["question_text"] = ""

    # ---- chat history ----
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 Sources"):
                    for i, c in enumerate(msg["sources"], 1):
                        st.html(
                            f'<div class="src-card">'
                            f'<div class="src-head">{i}. {c["source"]} — chunk {c["chunk_index"]}</div>'
                            f'{c["text"]}'
                            f'</div>'
                        )

    # ---- input row ----
    with st.container(border=True):
        col_text, col_mic = st.columns([14, 1])

        with col_text:
            typed = st.text_input(
                "Your question",
                value=st.session_state["question_text"],
                placeholder="Ask something about the document…",
                label_visibility="collapsed",
            )

        with col_mic:
            try:
                from streamlit_mic_recorder import mic_recorder

                audio = mic_recorder(
                    start_prompt="🎤",
                    stop_prompt="⏹",
                    just_once=True,
                    use_container_width=True,
                    key="mic",
                )

                if audio and audio.get("bytes"):
                    with st.spinner("Transcribing…"):
                        try:
                            transcript = transcribe_audio(audio["bytes"], filename="question.wav")
                            st.session_state["question_text"] = transcript
                            st.rerun()
                        except Exception as e:
                            st.error(f"Transcription failed: {e}")
            except ImportError:
                st.warning("pip install streamlit-mic-recorder")

        if typed != st.session_state["question_text"]:
            st.session_state["question_text"] = typed

        ask = st.button("✨ Get answer", type="primary")

    # ---- answer ----
    if ask:
        question = st.session_state["question_text"].strip()
        if not question:
            st.warning("Please type or record a question.")
        else:
            st.session_state["messages"].append({"role": "user", "content": question})

            with st.spinner("Retrieving · generating…"):
                chunks = retrieve(question, top_k=top_k)
                answer = answer_question(question, chunks)

            st.session_state["messages"].append({
                "role": "assistant",
                "content": answer,
                "sources": chunks,
            })
            st.session_state["question_text"] = ""
            st.rerun()