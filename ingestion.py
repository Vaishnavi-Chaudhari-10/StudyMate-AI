import os
import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "data" / "uploaded_pdfs"
VECTOR_DIR = ROOT / "vectorstore"
COLLECTION = "studymate_documents"

def get_embeddings():
    """Load a compact sentence-transformer embedding model locally."""
    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def get_vectorstore():
    """Open the persistent Chroma vector database."""
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION,
        persist_directory=str(VECTOR_DIR),
        embedding_function=get_embeddings(),
    )

def ingest_pdfs(uploaded_files):
    """Load PDFs, split pages into overlapping chunks, embed them and store them in Chroma."""
    if not uploaded_files:
        raise ValueError("No PDF files were provided.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    vectorstore = get_vectorstore()
    all_chunks = []
    indexed_names = []

    for upload in uploaded_files:
        if not upload.name.lower().endswith(".pdf"):
            continue
        safe_name = "".join(c for c in Path(upload.name).name if c.isalnum() or c in "._-")
        digest = hashlib.sha256(upload.getvalue()).hexdigest()[:16]
        stored_path = UPLOAD_DIR / f"{Path(safe_name).stem}_{digest}.pdf"
        if not stored_path.exists():
            stored_path.write_bytes(upload.getvalue())

        pages = PyPDFLoader(str(stored_path)).load()
        for page_doc in pages:
            page_doc.metadata["file_name"] = upload.name
            page_doc.metadata["page_number"] = int(page_doc.metadata.get("page", 0)) + 1
            page_doc.metadata["source"] = upload.name

        chunks = splitter.split_documents(pages)
        for i, chunk in enumerate(chunks):
            chunk.metadata["file_name"] = upload.name
            chunk.metadata["file_hash"] = digest
            chunk.metadata["page_number"] = int(chunk.metadata.get("page_number", 1))
            chunk.metadata["chunk_index"] = i
            all_chunks.append(chunk)
        indexed_names.append(upload.name)

    if not all_chunks:
        raise ValueError("No extractable text was found. Scanned PDFs may require OCR.")

    ids = [
        f"{doc.metadata['file_hash']}_{doc.metadata['chunk_index']}"
        for doc in all_chunks
    ]
    vectorstore.add_documents(documents=all_chunks, ids=ids)
    return {
        "files": indexed_names,
        "chunks": len(all_chunks),
        "message": f"Indexed {len(all_chunks)} chunks from {len(indexed_names)} PDF file(s)."
    }

def get_index_stats():
    """Return indexed chunk count and unique document count."""
    metadata = get_vectorstore().get(include=["metadatas"]).get("metadatas") or []
    names = {
        item.get("file_name", item.get("source", "Unknown"))
        for item in metadata if item
    }
    return {"chunks": len(metadata), "documents": len(names)}
