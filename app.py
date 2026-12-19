from pathlib import Path

import streamlit as st

import config
import rag

st.set_page_config(page_title="Local PDF Chat", page_icon="📄", layout="wide")
Path(config.PDF_DIR).mkdir(exist_ok=True)


@st.cache_resource
def get_vs():
    return rag.get_vectorstore()


@st.cache_data(ttl=30)
def installed_models() -> list[str]:
    try:
        import ollama
        names = [m.model for m in ollama.list().models]
        return [n for n in names if "embed" not in n] or [config.CHAT_MODEL]
    except Exception:
        return [config.CHAT_MODEL]


vs = get_vs()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📄 Local PDF Chat")

    st.subheader("Add documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Index PDFs", type="primary", disabled=not uploads):
        for f in uploads:
            path = Path(config.PDF_DIR) / f.name
            path.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                n = rag.ingest_pdf(path, vs)
            st.toast(f"{f.name}: {n} chunks indexed")
        st.rerun()

    st.subheader("Indexed documents")
    sources = rag.list_sources(vs)
    if not sources:
        st.caption("Nothing indexed yet.")
    for src in sources:
        c1, c2 = st.columns([5, 1])
        c1.write(Path(src).name)
        if c2.button("🗑️", key=f"del_{src}", help="Remove from index"):
            rag.delete_source(vs, src)
            st.rerun()

    st.subheader("Settings")
    models = installed_models()
    default = models.index(config.CHAT_MODEL) if config.CHAT_MODEL in models else 0
    model = st.selectbox("Chat model", models, index=default)
    k = st.slider("Chunks to retrieve (k)", 1, 10, config.TOP_K)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Chat ----------------
st.session_state.setdefault("messages", [])


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['file']}**, page {s['page']}")
            st.caption(s["text"])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if not sources:
    st.info("Upload and index a PDF in the sidebar to get started.")
    st.stop()

if question := st.chat_input("Ask a question about your PDFs"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            docs, stream = rag.answer_stream(vs, question, model, k)
        answer = st.write_stream(stream)
        src = [
            {
                "file": Path(d.metadata.get("source", "?")).name,
                "page": d.metadata.get("page", 0) + 1,
                "text": d.page_content[:400] + "...",
            }
            for d in docs
        ]
        show_sources(src)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": src}
    )