import hashlib
from pathlib  import Path
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

def load_pdfs():
    docs= []
    pdf_files = sorted(Path(config.PDF_DIR).glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in ./{config.PDF_DIR}")
    for pdf in pdf_files:
        pages = PyPDFLoader(str(pdf)).load()
        print(f"Loaded {pdf.name}: {len(pages)} pages")
        docs.extend(pages)
    return docs


def main():
    docs = load_pdfs()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks of text (max {config.CHUNK_SIZE} chars each)")

   
    # Deterministic IDs so re-running ingest updates instead of duplicating
    ids = [
        hashlib.md5(
            f"{c.metadata.get('source')}|{c.metadata.get('page')}|{c.page_content}".encode()
        ).hexdigest()
        for c in chunks
    ]

    vectorstore = Chroma(
        collection_name=config.COLLECTION,
        embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
        persist_directory=config.DB_DIR,
    )
    vectorstore.add_documents(chunks, ids=ids)
    print(f"Stored in ./{config.DB_DIR}")


if __name__ == "__main__":
    main()