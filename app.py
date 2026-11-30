import os
import streamlit as st
from dotenv import load_dotenv

from ingestion import ingest_pdfs, get_vectorstore, get_index_stats
from graph import build_rag_graph

load_dotenv()

# Groq retired this model for developer/free-tier accounts. Normalize stale
# environment values so the old model is never sent to the API.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
RETIRED_GROQ_MODELS = {"llama-3.3-70b-versatile"}
configured_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
if configured_model in RETIRED_GROQ_MODELS:
    configured_model = DEFAULT_GROQ_MODEL
os.environ["GROQ_MODEL"] = configured_model

# ---------------------------- Page setup ----------------------------
st.set_page_config(
    page_title="StudyMate AI | Your study space",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- Styling ----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --primary: #6D5DFB;
        --primary-dark: #5746E8;
        --ink: #172033;
        --muted: #718096;
        --surface: #FFFFFF;
        --line: #E9ECF4;
        --soft: #F5F6FC;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(109,93,251,.09), transparent 25rem),
            #F7F8FC;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(247,248,252,.82); }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }

    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.035em;
    }
    h1 { font-size: 2.25rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.45rem !important; font-weight: 750 !important; }
    h3 { font-size: 1.08rem !important; font-weight: 700 !important; }

    .brand-lockup { display:flex; align-items:center; gap:12px; margin-bottom: 1.7rem; }
    .brand-icon {
        width:46px; height:46px; display:flex; align-items:center; justify-content:center;
        border-radius:15px; color:white; font-size:23px;
        background:linear-gradient(135deg,#806FFF,#5746E8);
        box-shadow:0 8px 20px rgba(109,93,251,.25);
    }
    .brand-name { font:800 1.2rem 'Plus Jakarta Sans',sans-serif; color:#172033; }
    .brand-caption { font-size:.76rem; color:#8992A7; margin-top:2px; }

    .hero {
        padding: 28px 30px;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #5746E8 0%, #7868FA 55%, #9A8DFF 100%);
        box-shadow: 0 14px 35px rgba(91,75,226,.18);
        margin-bottom: 1.35rem;
        position:relative; overflow:hidden;
    }
    .hero:after {
        content:"✦"; position:absolute; right:7%; top:-36px;
        font-size:180px; color:rgba(255,255,255,.10); transform:rotate(14deg);
    }
    .hero-kicker { color:rgba(255,255,255,.78); font-size:.78rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    .hero-title { font:800 1.8rem 'Plus Jakarta Sans',sans-serif; margin:8px 0 6px; color:white; }
    .hero-copy { color:rgba(255,255,255,.86); font-size:.95rem; max-width:650px; }
    .hero-pill {
        display:inline-block; margin-top:17px; padding:7px 12px; border-radius:999px;
        color:white; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.2);
        font-size:.78rem; font-weight:600;
    }

    .metric-card {
        background:var(--surface); border:1px solid var(--line); border-radius:18px;
        padding:18px 19px; min-height:120px; box-shadow:0 4px 16px rgba(28,39,70,.035);
        transition:transform .18s ease, box-shadow .18s ease;
    }
    .metric-card:hover { transform:translateY(-3px); box-shadow:0 12px 24px rgba(28,39,70,.08); }
    .metric-label { color:var(--muted); font-size:.78rem; font-weight:600; }
    .metric-value { color:var(--ink); font:800 1.8rem 'Plus Jakarta Sans',sans-serif; margin-top:8px; }
    .metric-note { color:#98A1B3; font-size:.73rem; margin-top:3px; }
    .section-heading { display:flex; align-items:center; justify-content:space-between; margin:1.55rem 0 .8rem; }
    .section-sub { color:var(--muted); font-size:.84rem; margin-top:-5px; }

    .feature-card {
        background:white; border:1px solid var(--line); border-radius:18px;
        padding:19px; min-height:150px; box-shadow:0 4px 16px rgba(28,39,70,.03);
    }
    .feature-icon {
        width:38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;
        background:#F0EEFF;font-size:18px;margin-bottom:12px;
    }
    .feature-title { font-weight:700; color:var(--ink); margin-bottom:5px; }
    .feature-copy { color:var(--muted); font-size:.82rem; line-height:1.5; }

    .status-dot { display:inline-block;width:8px;height:8px;border-radius:50%;background:#22C58B;margin-right:7px; }
    .small-muted { color:#8992A7; font-size:.78rem; }
    .stButton > button {
        border-radius:11px; border:1px solid #E7E9F2; font-weight:650;
        transition:all .18s ease; min-height:2.65rem;
    }
    .stButton > button[kind="primary"] {
        background:linear-gradient(110deg,#6D5DFB,#5746E8); border:0; color:white;
        box-shadow:0 6px 14px rgba(109,93,251,.18);
    }
    .stButton > button:hover { border-color:#B8B0FF; transform:translateY(-1px); }
    .stTextInput input, .stTextArea textarea {
        border-radius:11px !important; border-color:#E5E8F1 !important;
    }
    [data-testid="stChatMessage"] {
        background:white; border:1px solid var(--line); border-radius:16px;
        padding:14px 16px; margin-bottom:12px;
    }
    [data-testid="stChatInput"] {
        border-radius:16px; border:1px solid #E1E4EF; box-shadow:0 5px 20px rgba(28,39,70,.05);
    }
    [data-testid="stTabs"] button { font-weight:650; }
    [data-testid="stExpander"] {
        border:1px solid var(--line); border-radius:13px; background:white;
    }
    .source-chip {
        display:inline-block; padding:5px 9px; margin:3px 4px 3px 0;
        border-radius:8px; background:#F1F0FF; color:#5A4AE6; font-size:.72rem; font-weight:700;
    }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- Session state ----------------------------
defaults = {
    "messages": [],
    "last_index_message": "",
    "indexed_this_session": 0,
    "active_prompt": "",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def render_metric(label, value, note, icon):
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="display:flex;justify-content:space-between;align-items:center">
                <div class="metric-label">{label}</div>
                <div style="font-size:20px">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 View {len(sources)} retrieved source passage(s)", expanded=False):
        for i, source in enumerate(sources, start=1):
            st.markdown(
                f"**{i}. {source.get('file', 'Unknown document')}** · Page {source.get('page', '—')}"
            )
            st.caption(source.get("preview", "No preview available."))
            if i != len(sources):
                st.divider()


def ask_question(question):
    """Run the existing LangGraph RAG pipeline and append the response to chat history."""
    question = question.strip()
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})

    if not api_key:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Please add your Groq API key in **Settings** in the sidebar.",
            "sources": [],
        })
        return

    try:
        stats_now = get_index_stats()
        if stats_now["chunks"] == 0:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "No study PDFs are indexed yet. Upload your PDFs in the sidebar and select **Index documents**.",
                "sources": [],
            })
            return

        vectorstore = get_vectorstore()
        rag = build_rag_graph(vectorstore, model_name)
        result = rag.invoke({"question": question})
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.get("answer", "I couldn't generate an answer."),
            "sources": result.get("sources", []),
        })
    except Exception as exc:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Something went wrong: {exc}",
            "sources": [],
        })


# ---------------------------- Sidebar ----------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-icon">📚</div>
            <div><div class="brand-name">StudyMate AI</div>
            <div class="brand-caption">Your personal study companion</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### ⚙️ Settings")
    api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Your key is used by the Groq chat model. Keep it private.",
    )
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
    model_name = st.text_input(
        "Groq model",
        value=configured_model,
        help="Use a model name supported by your Groq account.",
    )
    if model_name.strip() in RETIRED_GROQ_MODELS:
        st.warning("That Groq model has been retired. Using openai/gpt-oss-120b instead.")
        model_name = DEFAULT_GROQ_MODEL
    os.environ["GROQ_MODEL"] = model_name.strip()

    st.divider()
    st.markdown("### 📄 Your study library")
    uploads = st.file_uploader(
        "Add PDF notes or textbooks",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple PDF files at once.",
    )
    if uploads:
        st.caption(f"Selected {len(uploads)} PDF file(s)")
        for file in uploads:
            st.markdown(f"<span class='source-chip'>PDF · {file.name}</span>", unsafe_allow_html=True)

    if st.button(
        "✨  Index documents",
        type="primary",
        disabled=not uploads,
        use_container_width=True,
    ):
        if not api_key:
            st.error("Add your Groq API key before indexing.")
        else:
            try:
                with st.spinner("Reading PDFs, creating chunks and building your study library..."):
                    result = ingest_pdfs(uploads)
                st.session_state.last_index_message = result["message"]
                st.session_state.indexed_this_session += len(result.get("files", []))
                st.success(result["message"])
                st.rerun()
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    if st.session_state.last_index_message:
        st.success(st.session_state.last_index_message)

    st.divider()
    st.markdown("### 📊 Library status")
    try:
        sidebar_stats = get_index_stats()
        st.metric("Documents indexed", sidebar_stats["documents"])
        st.metric("Knowledge chunks", sidebar_stats["chunks"])
        if sidebar_stats["documents"]:
            st.markdown("<span class='status-dot'></span><span class='small-muted'>Your library is ready</span>", unsafe_allow_html=True)
        else:
            st.caption("Upload a PDF to create your library.")
    except Exception as exc:
        st.caption(f"Library status unavailable: {exc}")

    st.divider()
    if st.button("🗑️  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("StudyMate AI · Answers grounded in your uploaded PDFs")


# ---------------------------- Main dashboard ----------------------------
try:
    stats = get_index_stats()
except Exception:
    stats = {"documents": 0, "chunks": 0}

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">YOUR AI-POWERED STUDY SPACE</div>
        <div class="hero-title">Learn smarter. Study with confidence. ✨</div>
        <div class="hero-copy">
            Ask questions from your own notes, explore concepts, and get answers
            with references back to the PDFs you uploaded.
        </div>
        <div class="hero-pill">✦ Personal knowledge assistant · Powered by your documents</div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(4, gap="medium")
with metric_cols[0]:
    render_metric("PDF documents", stats["documents"], "Files in your study library", "📚")
with metric_cols[1]:
    render_metric("Knowledge chunks", stats["chunks"], "Searchable text passages", "🧩")
with metric_cols[2]:
    render_metric("Questions asked", sum(1 for m in st.session_state.messages if m["role"] == "user"), "In this conversation", "💬")
with metric_cols[3]:
    render_metric("Answers received", sum(1 for m in st.session_state.messages if m["role"] == "assistant"), "AI responses in this chat", "✨")

st.markdown('<div class="section-heading"><h2>Welcome to your study workspace</h2></div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Choose what you want to do next. Your uploaded PDFs stay at the centre of every answer.</div>', unsafe_allow_html=True)

overview_tab, chat_tab, workflow_tab, evaluation_tab = st.tabs(
    ["🏠 Overview", "💬 Ask StudyMate", "⚙️ How it works", "🧪 Try evaluation"]
)

with overview_tab:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """<div class="feature-card"><div class="feature-icon">📥</div>
            <div class="feature-title">1. Build your library</div>
            <div class="feature-copy">Upload class notes, reference PDFs or textbooks from the sidebar. StudyMate extracts and indexes their text.</div></div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """<div class="feature-card"><div class="feature-icon">🧠</div>
            <div class="feature-title">2. Ask in your own words</div>
            <div class="feature-copy">Ask for explanations, summaries or comparisons. The assistant searches your indexed study material first.</div></div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """<div class="feature-card"><div class="feature-icon">🔎</div>
            <div class="feature-title">3. Check the sources</div>
            <div class="feature-copy">Open the source panel under an answer to inspect the document name, page number and retrieved passage.</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("### 💡 Try asking")
    st.caption("Select a prompt to send it to the assistant.")
    prompt_cols = st.columns(2)
    prompts = [
        ("📖 Explain a concept", "Explain the most important concepts in my uploaded notes."),
        ("⚖️ Compare two topics", "Compare the two most important related concepts in my uploaded documents."),
        ("📝 Create revision notes", "Create concise revision notes from the key points in my uploaded documents."),
        ("🎯 Test my understanding", "Create five study questions based only on my uploaded documents."),
    ]
    for idx, (label, prompt) in enumerate(prompts):
        with prompt_cols[idx % 2]:
            if st.button(label, key=f"prompt_{idx}", use_container_width=True):
                st.session_state.active_prompt = prompt
                st.session_state.selected_tab = "chat"
                st.rerun()

    if stats["documents"] == 0:
        st.info("Your study library is empty. Add one or more PDFs from the sidebar to get started.")
    else:
        st.success(f"Your library is ready with {stats['documents']} document(s) and {stats['chunks']} searchable chunks.")

with chat_tab:
    st.markdown("### 💬 Ask your study material")
    st.markdown(
        '<div class="section-sub">Answers are generated from retrieved passages in your indexed PDFs. Expand sources to verify them.</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="feature-card" style="margin:15px 0 18px">
                <div class="feature-icon">👋</div>
                <div class="feature-title">Hey there, ready to learn?</div>
                <div class="feature-copy">Start with a question below. You can ask for definitions, comparisons, explanations or revision help.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "📚"):
            st.markdown(msg["content"])
            render_sources(msg.get("sources", []))

    # A prompt selected from the overview is placed into the chat input.
    if st.session_state.active_prompt:
        queued_prompt = st.session_state.active_prompt
        st.session_state.active_prompt = ""
        ask_question(queued_prompt)
        st.rerun()

    question = st.chat_input("Ask anything about your uploaded PDFs...")
    if question:
        with st.spinner("Searching your notes and preparing an answer..."):
            ask_question(question)
        st.rerun()

with workflow_tab:
    st.markdown("### ⚙️ Behind the scenes")
    st.markdown("StudyMate uses a Retrieval-Augmented Generation (RAG) workflow to ground responses in your study documents.")
    step_cols = st.columns(4)
    steps = [
        ("📄", "Upload", "Choose one or more PDF study files."),
        ("✂️", "Chunk", "Text is split into overlapping passages."),
        ("🔍", "Retrieve", "ChromaDB finds the four most relevant chunks."),
        ("🤖", "Generate", "LangGraph sends retrieved context to the Groq model."),
    ]
    for col, (icon, title, description) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""<div class="feature-card"><div class="feature-icon">{icon}</div>
                <div class="feature-title">{title}</div><div class="feature-copy">{description}</div></div>""",
                unsafe_allow_html=True,
            )

    st.markdown("### RAG pipeline")
    st.code("PDF upload  →  PyPDFLoader  →  Text splitter  →  HuggingFace embeddings  →  ChromaDB\n                                                                  ↓\nUser question  →  Retrieve top 4 chunks  →  Groq LLM  →  Answer + source references", language="text")

    with st.expander("View technical configuration"):
        st.markdown(
            """
            - **Chunk size:** 1000 characters
            - **Chunk overlap:** 150 characters
            - **Retrieval top-k:** 4 passages
            - **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
            - **Vector database:** ChromaDB
            - **Orchestration:** LangGraph
            - **Language model:** Groq (configured in the sidebar)
            """
        )

with evaluation_tab:
    st.markdown("### 🧪 Test how well your document assistant works")
    st.markdown("Run these sample questions after uploading suitable study notes. The assistant should only answer when the uploaded documents contain enough information.")
    tests = [
        ("In-scope factual query", "What is database normalization?"),
        ("In-scope comparison query", "Explain the difference between 2NF and 3NF."),
        ("Out-of-scope query", "Who won the FIFA World Cup in 2022?"),
    ]
    for i, (kind, prompt) in enumerate(tests, start=1):
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"**{i}. {kind}**")
                st.caption(prompt)
            with right:
                if st.button("Try it ↗", key=f"eval_{i}", use_container_width=True):
                    st.session_state.active_prompt = prompt
                    st.rerun()

    st.info("For the out-of-scope query, the expected behaviour is to say that sufficient information was not found if your uploaded PDFs do not discuss the World Cup.")

st.markdown(
    '<div style="text-align:center;color:#A0A7B6;font-size:.75rem;padding:28px 0 4px">Made for focused learning · StudyMate AI</div>',
    unsafe_allow_html=True,
)
