"""
Enterprise RAG Knowledge Assistant — Streamlit Frontend

Features:
  - Chat interface with message history
  - Document upload panel (PDF, DOCX, CSV, HTML)
  - Source citations with relevance scores
  - 👍 / 👎 feedback on every answer
  - Document library with delete
  - System health status
"""

import os
import json
import time
import uuid
import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")
API = f"{BACKEND}/api/v1"

# ─────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main theme */
:root {
    --primary: #4f46e5;
    --primary-light: #818cf8;
    --surface: #1e1e2e;
    --surface2: #2a2a3e;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --success: #10b981;
    --warning: #f59e0b;
    --error: #ef4444;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid #333;
}

/* Chat message user */
.user-msg {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    padding: 12px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 40px;
    font-size: 0.95rem;
    line-height: 1.5;
}

/* Chat message assistant */
.assistant-msg {
    background: #1e1e2e;
    border: 1px solid #333;
    color: #e2e8f0;
    padding: 16px 20px;
    border-radius: 4px 18px 18px 18px;
    margin: 8px 40px 8px 0;
    font-size: 0.95rem;
    line-height: 1.6;
}

/* Source card */
.source-card {
    background: #252540;
    border: 1px solid #3a3a5c;
    border-left: 3px solid #4f46e5;
    padding: 10px 14px;
    border-radius: 8px;
    margin: 6px 0;
    font-size: 0.82rem;
    color: #94a3b8;
}

.source-card .filename {
    color: #818cf8;
    font-weight: 600;
}

.source-card .snippet {
    color: #cbd5e1;
    margin-top: 4px;
    font-style: italic;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 400px;
}

.score-badge {
    display: inline-block;
    background: #4f46e5;
    color: white;
    padding: 1px 7px;
    border-radius: 12px;
    font-size: 0.75rem;
    margin-left: 8px;
}

/* Status badge */
.badge-ready { color: #10b981; }
.badge-processing { color: #f59e0b; }
.badge-failed { color: #ef4444; }
.badge-pending { color: #94a3b8; }

/* Latency indicator */
.latency {
    font-size: 0.75rem;
    color: #64748b;
    margin-top: 6px;
}

/* Title */
.app-title {
    font-size: 1.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = set()


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────
def api_get(path, **kwargs):
    try:
        r = requests.get(f"{API}{path}", timeout=15, **kwargs)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def api_post(path, **kwargs):
    try:
        r = requests.post(f"{API}{path}", timeout=60, **kwargs)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def status_badge(status):
    cls = f"badge-{status}"
    icons = {"ready": "✅", "processing": "⏳", "failed": "❌", "pending": "🕐"}
    icon = icons.get(status, "•")
    return f'<span class="{cls}">{icon} {status}</span>'


# ─────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="app-title">🧠 RAG Assistant</div>', unsafe_allow_html=True)
    st.caption("Enterprise Knowledge Base")
    st.divider()

    # ── Health status ──────────────────────────────────────────
    with st.expander("🟢 System Status", expanded=False):
        try:
            health = requests.get(f"{BACKEND}/health", timeout=5).json()
        except Exception:
            health = {"error": "unreachable"}
        if "error" not in health:
            col1, col2 = st.columns(2)
            col1.metric("Documents", health.get("total_documents", 0))
            col2.metric("Chunks", health.get("total_chunks", 0))
            st.write(f"PostgreSQL: `{health.get('postgres', '?')}`")
            st.write(f"Redis: `{health.get('redis', '?')}`")
            st.write(f"Vector Store: `{health.get('vector_store', '?')}`")
        else:
            st.error("Backend unreachable")

    st.divider()

    # ── Document upload ────────────────────────────────────────
    st.subheader("📤 Upload Document")
    uploaded_file = st.file_uploader(
        "Drop a file here",
        type=["pdf", "docx", "csv", "html"],
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)
    uploader_name = col1.text_input("Uploader", value="user", key="uploader")
    access_level = col2.selectbox("Access", ["user", "admin"], key="access")

    if uploaded_file and st.button("⬆️ Ingest Document", use_container_width=True):
        with st.spinner(f"Uploading {uploaded_file.name}..."):
            result = requests.post(
                f"{API}/documents/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                data={"uploaded_by": uploader_name, "role_access": access_level},
                timeout=60,
            )
            if result.status_code in (200, 201, 202):
                st.success(f"✅ Queued: {uploaded_file.name}")
            else:
                st.error(f"Upload failed: {result.text}")

    st.divider()

    # ── Document library ───────────────────────────────────────
    st.subheader("📚 Document Library")
    docs_data = api_get("/documents/")
    if "error" not in docs_data:
        docs = docs_data.get("documents", [])
        if not docs:
            st.info("No documents yet. Upload one above!")
        for doc in docs:
            with st.expander(f"📄 {doc['filename'][:30]}", expanded=False):
                st.markdown(
                    f"{status_badge(doc['status'])} &nbsp; "
                    f"**{doc['total_chunks']}** chunks | "
                    f"**{doc.get('total_pages', '?')}** pages",
                    unsafe_allow_html=True,
                )
                st.caption(f"ID: {doc['id'][:8]}... | {doc['file_type'].upper()}")
                if st.button("🗑️ Delete", key=f"del_{doc['id']}", use_container_width=True):
                    r = requests.delete(f"{API}/documents/{doc['id']}", timeout=15)
                    if r.status_code == 204:
                        st.success("Deleted")
                        st.rerun()
                    else:
                        st.error("Delete failed")
    else:
        st.warning("Could not load documents")

    st.divider()

    # ── Settings ───────────────────────────────────────────────
    st.subheader("⚙️ Query Settings")
    top_k = st.slider("Sources to retrieve", 1, 15, 5)
    user_role = st.selectbox("Your role", ["user", "admin"])

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()


# ─────────────────────────────────────────────────────────────────────
# Main chat area
# ─────────────────────────────────────────────────────────────────────
st.markdown("## 💬 Ask Your Documents")
st.caption("Powered by Groq LLaMA · FAISS · Hybrid BM25 · Source-cited answers")

# ── Display message history ────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        data = msg["data"]
        st.markdown(f'<div class="assistant-msg">{data["answer"]}</div>', unsafe_allow_html=True)

        # Sources
        if data.get("sources"):
            with st.expander(f"📎 {len(data['sources'])} source(s) cited", expanded=False):
                for src in data["sources"]:
                    loc = f"Page {src['page_number']}" if src.get("page_number") else f"Row {src.get('row_number', '?')}"
                    score_pct = int(src["relevance_score"] * 100)
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="filename">📄 {src["filename"]}</span> — {loc}'
                        f'<span class="score-badge">{score_pct}%</span>'
                        f'<div class="snippet">"{src["snippet"][:120]}..."</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Metadata row
        col1, col2, col3 = st.columns([2, 2, 3])
        col1.markdown(f'<div class="latency">⚡ {data.get("latency_ms", "?")}ms</div>', unsafe_allow_html=True)
        if data.get("cached"):
            col2.markdown('<div class="latency">💾 cached</div>', unsafe_allow_html=True)
        if data.get("expanded_query"):
            col3.markdown(f'<div class="latency">🔍 expanded: _{data["expanded_query"][:50]}_</div>', unsafe_allow_html=True)

        # Feedback
        qid = data.get("query_id")
        if qid and qid not in st.session_state.feedback_given:
            fb_col1, fb_col2, _ = st.columns([1, 1, 8])
            if fb_col1.button("👍", key=f"up_{qid}"):
                requests.post(f"{API}/feedback/", json={"query_id": qid, "feedback": 1}, timeout=5)
                st.session_state.feedback_given.add(qid)
                st.toast("Thanks for the feedback!")
            if fb_col2.button("👎", key=f"dn_{qid}"):
                requests.post(f"{API}/feedback/", json={"query_id": qid, "feedback": -1}, timeout=5)
                st.session_state.feedback_given.add(qid)
                st.toast("Noted — we'll improve!")

        st.divider()


# ── Query input ────────────────────────────────────────────────────
query = st.chat_input("Ask anything about your documents...")

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("🔍 Searching knowledge base..."):
        response = api_post(
            "/query/",
            json={
                "query": query,
                "session_id": st.session_state.session_id,
                "top_k": top_k,
                "role": user_role,
            },
        )

    if "error" in response:
        st.error(f"Error: {response['error']}")
    else:
        st.session_state.messages.append({
            "role": "assistant",
            "data": response,
        })

    st.rerun()


# ── Empty state ────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #64748b;">
        <div style="font-size: 4rem; margin-bottom: 16px;">🧠</div>
        <div style="font-size: 1.2rem; font-weight: 600; color: #94a3b8;">
            Your enterprise knowledge assistant is ready
        </div>
        <div style="margin-top: 12px;">
            Upload documents on the left, then ask questions here.
        </div>
        <div style="margin-top: 20px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;">
            <span style="background:#1e1e2e; border:1px solid #333; padding:8px 16px; border-radius:20px; font-size:0.85rem;">
                📄 "Summarize the Q3 revenue report"
            </span>
            <span style="background:#1e1e2e; border:1px solid #333; padding:8px 16px; border-radius:20px; font-size:0.85rem;">
                🔍 "What are the main risks in the contract?"
            </span>
            <span style="background:#1e1e2e; border:1px solid #333; padding:8px 16px; border-radius:20px; font-size:0.85rem;">
                📊 "Show sales figures for January"
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)