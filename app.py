"""
app.py

AI Research Assistant — RAG application over indexed research papers.
- Loads the pre-built Chroma vector database (chroma_db/)
- Uses Groq LLM + HuggingFace embeddings (all-MiniLM-L6-v2)
- Supports Streamlit Secrets for zero-login public demos, with sidebar fallback locally
- Provides a polished chat interface with clickable sample prompts and expandable PDF citations
"""

import html
import os
import time
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

DB_FOLDER = "chroma_db"
MODEL_NAME = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SAMPLE_QUESTIONS = [
    "What topics and methodologies do these research papers cover?",
    "What is the N24News dataset and how was it constructed?",
    "How do the papers combine textual, visual, and social-context signals?",
    "What evidence annotation schemes and evaluation methods are discussed?",
]

# ----- PAGE CONFIG -----
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----- CUSTOM STYLING -----
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 980px;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.12) 0%, rgba(14, 165, 233, 0.10) 100%);
        border: 1px solid rgba(79, 70, 229, 0.25);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        opacity: 0.85;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        background: rgba(79, 70, 229, 0.14);
        border: 1px solid rgba(79, 70, 229, 0.3);
    }
    .meta-caption {
        font-size: 0.8rem;
        opacity: 0.7;
        margin-top: 0.35rem;
    }
    .source-card {
        border-left: 3px solid #4F46E5;
        padding: 0.4rem 0.85rem;
        margin: 0.25rem 0;
        background: rgba(79, 70, 229, 0.05);
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    div.stButton > button {
        border-radius: 10px;
        text-align: left;
        transition: border-color 0.15s ease, transform 0.1s ease;
    }
    div.stButton > button:hover {
        border-color: #4F46E5;
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_secret(key: str):
    """Read a secret from Streamlit Secrets (for public deployment) or environment variables."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key)


@st.cache_resource(show_spinner="Loading vector database...")
def load_database():
    """Loads the already-built Chroma database from disk once and caches it."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_db = Chroma(persist_directory=DB_FOLDER, embedding_function=embedding_model)
    return vector_db


def get_db_stats(vector_db):
    """Safely inspect chunk count and indexed paper filenames from Chroma."""
    try:
        data = vector_db._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        files = sorted(
            {
                os.path.basename(m.get("source", "unknown").replace("\\", "/"))
                for m in metadatas
                if isinstance(m, dict) and m.get("source")
            }
        )
        return len(metadatas), files
    except Exception:
        return None, []


# ----- API KEY (uses Streamlit Secrets / env var for public demo; falls back to sidebar input) -----
groq_api_key = get_secret("GROQ_API_KEY")

if not groq_api_key:
    groq_api_key = st.sidebar.text_input("Enter your Groq API key", type="password")

if not groq_api_key:
    st.info(
        "Enter your free Groq API key in the sidebar to get started (console.groq.com), "
        "or configure GROQ_API_KEY in Streamlit Secrets for public access."
    )
    st.stop()

os.environ["GROQ_API_KEY"] = groq_api_key

# Load vector DB & stats
vector_db = load_database()
chunk_count, indexed_files = get_db_stats(vector_db)

# ----- SIDEBAR -----
with st.sidebar:
    st.markdown("### 📄 AI Research Assistant")
    st.caption(
        "Retrieval-Augmented Generation (RAG) over a curated collection of research papers, "
        "with page-level source citations."
    )

    st.divider()

    st.markdown("#### Knowledge Base")
    col1, col2 = st.columns(2)
    col1.metric("Papers", len(indexed_files) if indexed_files else "11")
    col2.metric("Chunks", f"{chunk_count:,}" if chunk_count else "Indexed")

    if indexed_files:
        with st.expander(f"View indexed papers ({len(indexed_files)})"):
            for fname in indexed_files:
                st.markdown(f"- `{fname}`")

    st.divider()

    st.markdown("#### Settings")
    top_k = st.slider(
        "Retrieved chunks (top-k)",
        min_value=3,
        max_value=10,
        value=6,
        help="Number of relevant paper excerpts passed to the LLM for each question.",
    )

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("#### Architecture")
    st.markdown(
        f"- **Embeddings:** `{EMBEDDING_MODEL.split('/')[-1]}`\n"
        f"- **Vector Store:** `ChromaDB`\n"
        f"- **LLM:** `Groq ({MODEL_NAME})`\n"
        f"- **Grounding:** Strict excerpt-only citations"
    )

# ----- PROMPT & QA CHAIN -----
PROMPT_TEMPLATE = """
Use the following excerpts from research papers to answer the question.
The excerpts may describe the answer using different wording than the question — read carefully and connect related terms before concluding the answer isn't present.
Only say "I couldn't find this in the loaded papers" if none of the excerpts are relevant at all. If the excerpts partially address the question, answer with what they say and note what's missing.

Excerpts:
{context}

Question: {question}

Answer:
"""

prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])
llm = ChatGroq(model=MODEL_NAME, temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_db.as_retriever(search_kwargs={"k": top_k}),
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,
)


def extract_sources(source_documents):
    """Deduplicate retrieved chunks by (filename, page) and return clean source dicts."""
    seen = set()
    sources = []
    for doc in source_documents:
        raw_source = doc.metadata.get("source", "unknown file")
        clean_filename = os.path.basename(raw_source.replace("\\", "/"))
        raw_page = doc.metadata.get("page", None)
        page_number = raw_page + 1 if isinstance(raw_page, int) else "unknown"

        key = (clean_filename, page_number)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "filename": clean_filename,
                "page": page_number,
                "content": doc.page_content.strip(),
            }
        )
    return sources


def render_sources(sources):
    """Display expandable source citations cleanly."""
    if not sources:
        return
    with st.expander(f"📚 View {len(sources)} cited source(s)", expanded=False):
        for src in sources:
            st.markdown(
                f"**{src['filename']}** — Page `{src['page']}`"
            )
            safe_content = html.escape(src["content"]).replace("\n", "<br>")
            st.markdown(
                f"<div class='source-card'>{safe_content}</div>",
                unsafe_allow_html=True,
            )


# ----- HERO HEADER -----
paper_badge = f"{len(indexed_files)} Research Papers" if indexed_files else "Research Papers"
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">📄 AI Research Assistant</div>
        <div class="hero-subtitle">
            Ask questions across the indexed research papers and get grounded answers with exact page citations.
        </div>
        <div class="badge-row">
            <span class="badge">RAG Pipeline</span>
            <span class="badge">{paper_badge}</span>
            <span class="badge">ChromaDB</span>
            <span class="badge">Groq LLM</span>
            <span class="badge">Page-Level Citations</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----- CHAT STATE -----
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ----- STARTER PROMPTS (shown when chat is empty) -----
if not st.session_state.messages:
    st.markdown("#### Try asking:")
    cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if cols[idx % 2].button(f"💡 {sample}", key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample
            st.rerun()

# ----- RENDER CHAT HISTORY -----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("elapsed") is not None:
                st.markdown(
                    f"<div class='meta-caption'>⚡ Answered in {msg['elapsed']:.2f}s · "
                    f"{len(msg.get('sources', []))} source(s) cited</div>",
                    unsafe_allow_html=True,
                )
            render_sources(msg.get("sources", []))

# ----- CHAT INPUT -----
typed_question = st.chat_input("Ask a question about the research papers...")
question = typed_question or st.session_state.pending_question
if st.session_state.pending_question:
    st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers and generating grounded answer..."):
            start_time = time.perf_counter()
            result = qa_chain.invoke({"query": question})
            elapsed = time.perf_counter() - start_time

        answer = result["result"]
        sources = extract_sources(result.get("source_documents", []))

        st.markdown(answer)
        st.markdown(
            f"<div class='meta-caption'>⚡ Answered in {elapsed:.2f}s · "
            f"{len(sources)} source(s) cited</div>",
            unsafe_allow_html=True,
        )
        render_sources(sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "elapsed": elapsed,
        }
    )
