from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.embedding_model, google_api_key=settings.google_api_key
)

# cosine space so that relevance score = 1 - distance (higher is better)
vectorstore = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory=settings.chroma_dir,
    collection_metadata={"hnsw:space": "cosine"},
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
)


def ingest_file(path: Path, original_name: str, document_id: int | None = None) -> int:
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif ext in (".txt", ".md"):
        docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        raise ValueError("No readable text found in this file.")
    for c in chunks:
        c.metadata["source"] = original_name
        if document_id is not None:
            c.metadata["document_id"] = document_id  # lets us delete this document later

    for i in range(0, len(chunks), 50):  # small batches keep Gemini rate limits happy
        vectorstore.add_documents(chunks[i : i + 50])
    return len(chunks)


def delete_document_chunks(document_id: int, filename: str) -> int:
    """Remove every chunk of one document from Chroma. Returns how many were deleted.

    New uploads carry `document_id` in their metadata. Chunks indexed before that
    field existed only have `source`, so those are matched by filename as a fallback.
    """
    found = vectorstore.get(where={"source": filename}, include=["metadatas"])
    ids = [
        cid
        for cid, meta in zip(found["ids"], found["metadatas"])
        if (meta or {}).get("document_id") in (None, document_id)
    ]
    if ids:
        vectorstore.delete(ids=ids)
    return len(ids)