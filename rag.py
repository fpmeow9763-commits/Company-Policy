import hashlib
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
DATA = BASE / "data"
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "models/gemini-embedding-001"


def data_version():
    """Changes whenever a PDF is added, edited or removed."""
    h = hashlib.sha256(EMBED_MODEL.encode())
    for pdf in sorted(DATA.glob("*.pdf")):
        h.update(pdf.name.encode() + pdf.read_bytes())
    return h.hexdigest()[:16]


def load_chunks():
    pages = [
        Document(page_content=page.extract_text() or "",
                 metadata={"source": pdf.name, "page": i})
        for pdf in sorted(DATA.glob("*.pdf"))
        for i, page in enumerate(PdfReader(pdf).pages, 1)
    ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(pages)


def build_store(version):
    chunks = load_chunks()
    if not chunks:
        raise ValueError("No readable text found. Add text-based PDFs to the data folder.")
    store = Chroma(
        collection_name=f"policy_{version}",
        embedding_function=GoogleGenerativeAIEmbeddings(model=EMBED_MODEL),
        persist_directory=str(BASE / "chroma_db"),
    )
    ids = [str(i) for i in range(len(chunks))]
    done = set(store.get()["ids"])
    todo = [(i, c) for i, c in zip(ids, chunks) if i not in done]
    for start in range(0, len(todo), 20):  # small batches for free tier limits
        batch = todo[start:start + 20]
        for attempt in range(4):
            try:
                store.add_documents([c for _, c in batch], ids=[i for i, _ in batch])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(30)
    return store


def answer(store, question, history):
    past = [m["content"] for m in history if m["role"] == "user"][-1:]
    docs = store.similarity_search(" ".join(past + [question]), k=4)
    context = "\n\n".join(
        f"[{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}" for d in docs
    )
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    prompt = (
        "You are a company policy assistant. Answer only from the context. "
        "If the answer is not there, say you could not find it in the policy. "
        "Be brief and cite the file name and page.\n\n"
        f"Context:\n{context}\n\nChat so far:\n{chat}\n\nQuestion: {question}"
    )
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, max_retries=3)
    for chunk in llm.stream(prompt):
        yield str(chunk.text)
