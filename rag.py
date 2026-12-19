import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the context below. "
     "If the answer is not in the context, say \"I couldn't find that in the document.\" "
     "Do not make things up.\n\nContext:\n{context}"),
    ("human", "{question}"),
])

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
        persist_directory=config.DB_DIR,
    )


def ingest_pdf(path: Path, vs: Chroma) -> int:
    """Load, split and store one PDF. Returns number of chunks."""
    pages = PyPDFLoader(str(path)).load()
    chunks = _splitter.split_documents(pages)
    ids = [
        hashlib.md5(
            f"{c.metadata.get('source')}|{c.metadata.get('page')}|{c.page_content}".encode()
        ).hexdigest()
        for c in chunks
    ]
    if chunks:
        vs.add_documents(chunks, ids=ids)
    return len(chunks)


def list_sources(vs: Chroma) -> list[str]:
    metas = vs.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas if m and "source" in m})


def delete_source(vs: Chroma, source: str) -> None:
    vs.delete(where={"source": source})


def answer_stream(vs: Chroma, question: str, model: str, k: int):
    """Returns (retrieved_docs, token_generator)."""
    docs = vs.as_retriever(search_kwargs={"k": k}).invoke(question)
    context = "\n\n---\n\n".join(
        f"[{Path(d.metadata.get('source', '?')).name} | page {d.metadata.get('page', 0) + 1}]\n"
        f"{d.page_content}"
        for d in docs
    )
    llm = ChatOllama(model=model, temperature=0, num_ctx=8192)
    chain = PROMPT | llm | StrOutputParser()
    return docs, chain.stream({"context": context, "question": question})