"""
retrieval.py

Handles everything related to getting documents INTO and OUT OF the vector store:
- Loading & chunking PDFs
- Creating embeddings
- Persisting/querying the Chroma vector store
- Top-k similarity retrieval
"""

import os
import uuid
from pathlib import Path
from typing import List, Dict, Any
import requests

import numpy as np
import chromadb

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --- Paths & Directories ---
BASE_DIR = Path(__file__).resolve().parent
VECTOR_DB = BASE_DIR / "data" / "vector_store"


# --- 1. Document Processing & Splitting ---

def process_pdfs(pdf_directory: str):
    """Loads all PDFs in a directory (recursively) into LangChain Documents."""
    pdf_dir = Path(pdf_directory)
    pdf_documents = []
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files in '{pdf_directory}'")

    for pdf_file in pdf_files:
        try:
            loader = PDFPlumberLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"
            pdf_documents.extend(documents)
            print(f"Successfully loaded: {pdf_file.name}")
        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    print(f"Total PDF pages loaded: {len(pdf_documents)}")
    return pdf_documents


def split_docs(documents, chunk_size=1000, chunk_overlap=200):
    """Splits loaded documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)


# --- 2. Embeddings ---

# class EmbeddingMan:
#     def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
#         self.model_name = model_name
#         self.model = SentenceTransformer(self.model_name)

#     def create_embeddings(self, texts: List[str]) -> np.ndarray:
#         return self.model.encode(texts, show_progress_bar=True)

class EmbeddingMan:
    def __init__(self, model_name: str = "google/embeddinggemma-300m"):
        self.model_name = model_name
        
        # Notice we changed the end of the URL to 'feature-extraction'
        self.api_url = f"https://router.huggingface.co/hf-inference/models/{self.model_name}/pipeline/feature-extraction"
        
        # Pulling the token from the environment variable (Ensure it matches your Render settings)
        token = os.environ.get("HF_API_TOKEN") 
        if not token:
            raise ValueError("HF_API_TOKEN environment variable is missing.")
            
        self.headers = {
            "Authorization": f"Bearer {token}",
        }

    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        print(f"Fetching embeddings for {len(texts)} chunks via Hugging Face API...")
        
        # The feature-extraction API accepts a simple list of strings
        payload = {"inputs": texts}
        
        response = requests.post(self.api_url, headers=self.headers, json=payload)
        
        if response.status_code != 200:
            raise Exception(f"API Request Failed: {response.status_code} - {response.text}")
            
        # The API returns a list of vector lists. 
        embeddings_list = response.json()
        
        # Convert it to a numpy array so it flawlessly replaces your SentenceTransformer setup
        return np.array(embeddings_list)


# --- 3. Vector Store ---

class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = VECTOR_DB):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def clear_database(self):
        """Deletes the current collection and creates a fresh, empty one."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("Vector database cleared.")

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Document count does not match embedding count.")

        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")
            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)
            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents_text
        )


# --- 4. Retriever ---

class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingMan):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 3, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.create_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            for doc_id, document, metadata, distance in zip(
                results['ids'][0], results['documents'][0], results['metadatas'][0], results['distances'][0]
            ):
                similarity_score = 1 - distance
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'content': document,
                        'metadata': metadata,
                        'similarity_score': similarity_score
                    })
        return retrieved_docs


def ingest_directory(vector_store: VectorStore, embedding_manager: EmbeddingMan, directory: str) -> int:
    """Convenience helper: load -> split -> embed -> store. Returns chunk count."""
    all_docs = process_pdfs(directory)
    chunks = split_docs(all_docs)
    if chunks:
        texts = [doc.page_content for doc in chunks]
        embeddings = embedding_manager.create_embeddings(texts)
        vector_store.add_documents(chunks, embeddings)
    return len(chunks) if chunks else 0