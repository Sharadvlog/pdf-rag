import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
import rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(config.PDF_DIR).mkdir(exist_ok=True)
    app.state.vs = rag.get_vectorstore()
    yield


app = FastAPI(title="Local PDF RAG", version="1.0", lifespan=lifespan)


# ---------- schemas ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=config.TOP_K, ge=1, le=20)
    model: str = config.CHAT_MODEL


class SourceOut(BaseModel):
    file: str
    page: int
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


def to_sources(docs) -> list[dict]:
    return [
        {
            "file": Path(d.metadata.get("source", "?")).name,
            "page": d.metadata.get("page", 0) + 1,
            "text": d.page_content[:400],
        }
        for d in docs
    ]


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------- endpoints ----------
@app.get("/health")
def health():
    try:
        import ollama
        ollama.list()
        return {"status": "ok", "ollama": "up"}
    except Exception:
        return {"status": "degraded", "ollama": "down"}


@app.post("/documents", status_code=201)
def upload_documents(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        name = Path(f.filename or "").name          # strip any path components
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name or 'file'} is not a PDF")
        path = Path(config.PDF_DIR) / name
        path.write_bytes(f.file.read())
        try:
            n = rag.ingest_pdf(path, app.state.vs)
        except ConnectionError:
            raise HTTPException(503, "Ollama is not reachable")
        results.append({"file": name, "chunks": n})
    return {"indexed": results}


@app.get("/documents")
def list_documents():
    return {"documents": [Path(s).name for s in rag.list_sources(app.state.vs)]}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    name = Path(filename).name
    source = str(Path(config.PDF_DIR) / name)       # matches the metadata stored at ingest
    if source not in rag.list_sources(app.state.vs):
        raise HTTPException(404, f"{name} is not indexed")
    rag.delete_source(app.state.vs, source)
    return {"deleted": name}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        docs, stream = rag.answer_stream(app.state.vs, req.question, req.model, req.k)
        answer = "".join(stream)
    except ConnectionError:
        raise HTTPException(503, "Ollama is not reachable")
    return {"answer": answer, "sources": to_sources(docs)}


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """Server-Sent Events: one `sources` event, many `token` events, then `done`."""
    try:
        docs, stream = rag.answer_stream(app.state.vs, req.question, req.model, req.k)
    except ConnectionError:
        raise HTTPException(503, "Ollama is not reachable")

    def events():
        yield sse("sources", to_sources(docs))
        try:
            for token in stream:
                yield sse("token", token)
        except Exception as e:
            yield sse("error", str(e))
        yield sse("done", True)

    return StreamingResponse(events(), media_type="text/event-stream")
