"""
app.py

FastAPI wiring only: endpoints, request/response models, and app lifecycle.
Ingestion logic lives in retrieval.py; generation logic lives in llm.py.
"""

import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from openai import OpenAI
import uvicorn

from retrieval import (
    BASE_DIR,
    EmbeddingMan,
    VectorStore,
    RAGRetriever,
    ingest_directory,
)
# Fixed import: changed 'generation' to 'llm'
from generation import get_ai_client, rag_with_sources


# --- Global State ---
rag_retriever: Optional[RAGRetriever] = None
ai_client: Optional[OpenAI] = None


def initialize_rag(force_reindex: bool = False):
    global rag_retriever, ai_client

    if rag_retriever is not None and ai_client is not None and not force_reindex:
        return rag_retriever, ai_client

    ai_client = get_ai_client()

    embedding_manager = EmbeddingMan()
    vectorstore = VectorStore()

    print(f"Vector store ready with {vectorstore.count()} chunks. Waiting for uploads via /upload.")

    rag_retriever = RAGRetriever(vectorstore, embedding_manager)
    return rag_retriever, ai_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan manager — initializes resources once on server start."""
    print("Initializing RAG pipeline for FastAPI...")
    initialize_rag()
    yield
    print("Shutting down RAG service...")


app = FastAPI(title="RAG PDF Search API", lifespan=lifespan)


# --- Pydantic Schemas ---

class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    text: str
    model: str  # <-- Mandatory field. Will throw an error if frontend doesn't send it.
    top_k: int
    chat_history: List[ChatMessage] = []


class SourceMetadata(BaseModel):
    source_file: str
    page: Optional[int] = None
    similarity_score: float
    snippet: str
    full_metadata: Dict[str, Any]


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceMetadata]
    chat_history: List[ChatMessage] = []


# --- Endpoints ---

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "vector_store_chunks": rag_retriever.vector_store.count() if rag_retriever else 0
    }


@app.post("/ask_with_source", response_model=AskResponse)
def ask_text(request: AskRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Query text must not be empty")
        
    if not request.model or not request.model.strip():
        raise HTTPException(status_code=400, detail="Model selection is mandatory")

    try:
        hist_dicts = [msg.model_dump() for msg in request.chat_history]
        answer = rag_with_sources(
            query=request.text.strip(), 
            retriever=rag_retriever, 
            client=ai_client, 
            model=request.model.strip(),  # <-- Pass the selected model to llm.py
            top_k=request.top_k, 
            chat_history=hist_dicts
        )
        return AskResponse(**answer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG execution failed: {exc}") from exc


@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    for file in files:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"File '{file.filename}' is not a PDF. Only PDFs are allowed."
            )

    # 1. Clear database
    rag_retriever.vector_store.clear_database()

    # 2. Temporary save & process
    temp_dir = BASE_DIR / "temp_uploads"
    temp_dir.mkdir(exist_ok=True)

    try:
        saved_filenames = []
        for file in files:
            temp_path = temp_dir / file.filename
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_filenames.append(file.filename)

        # 3. Process, chunk, embed, store
        n_chunks = ingest_directory(rag_retriever.vector_store, rag_retriever.embedding_manager, str(temp_dir))

        return {
            "status": "success",
            "message": f"Processed {len(files)} PDF(s) and reset memory.",
            "files_processed": saved_filenames,
            "chunks_loaded": n_chunks
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDFs: {str(e)}")

    finally:
        # 4. Clean up temporary files
        for temp_file in temp_dir.glob("*"):
            if temp_file.is_file():
                temp_file.unlink()


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)