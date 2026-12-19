from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
import config

vectorstore = Chroma(
    collection_name=config.COLLECTION,
    embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
    persist_directory=config.DB_DIR,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})

llm = ChatOllama(model=config.CHAT_MODEL, temperature=0, num_ctx=8192)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the context below. "
     "If the answer is not in the context, say \"I couldn't find that in the document.\" "
     "Do not make things up.\n\nContext:\n{context}"),
    ("human", "{question}"),
])

chain = prompt | llm | StrOutputParser()

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('source', '?')} | page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


def ask(question: str):
    docs = retriever.invoke(question)
    context = format_docs(docs)

    print("\nAnswer: ", end="", flush=True)
    for token in chain.stream({"context": context, "question": question}):
        print(token, end="", flush=True)

    print("\n\nSources:")
    for d in docs:
        print(f"  - {d.metadata.get('source')} (page {d.metadata.get('page', 0) + 1})")

if __name__ == "__main__":
    print("Ask a question about the PDFs in the ./data directory (Ctype 'quit' to exit):")
    while True:
        q= input("\n> ").strip()
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        ask(q)
