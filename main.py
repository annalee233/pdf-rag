import os
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from retriever import retrieve
from llm_client import generate_answer

from chunker import chunk_pages
from embedder import embed_chunks
from vector_store import store_chunks, get_collection

from dotenv import load_dotenv
load_dotenv()

from pdf_parser import load_pdfs_from_folder, extract_text_from_pdf
from fastapi import FastAPI, HTTPException, UploadFile, File
import shutil

# Create the FastAPI app
app = FastAPI(
    title="PDF RAG API",
    description="Ask questions about PDF documents and get cited answers"
)

# CORS middleware — this allows your frontend to talk to your backend
# Without this, browsers will block requests from the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic models ---
# These define the shape of requests and responses
# FastAPI uses these to validate incoming data automatically

class QueryRequest(BaseModel):
    question: str

class SourceModel(BaseModel):
    source: str
    page: int
    text: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceModel]


# --- Startup event ---
# This runs once when the server starts
# It checks if ChromaDB already has data, and if not, runs ingestion

@app.on_event("startup")
async def startup_event():
    collection = get_collection()
    existing = collection.count()

    if existing == 0:
        print("No data found in ChromaDB. Running ingestion pipeline...")
        pages = load_pdfs_from_folder("./pdfs")
        chunks = chunk_pages(pages)
        embedded_chunks = embed_chunks(chunks)
        store_chunks(embedded_chunks)
        print("Ingestion complete.")
    else:
        print(f"ChromaDB already contains {existing} chunks. Skipping ingestion.")


# --- Routes ---

@app.get("/")
def root():
    """Health check endpoint"""
    return {"status": "running", "message": "PDF RAG API is live"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Takes a question, retrieves relevant chunks, and returns
    an LLM-generated answer with source citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    chunks = retrieve(request.question)
    result = generate_answer(request.question, chunks)

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"]
    )


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Accepts a PDF file, runs it through the ingestion pipeline,
    and adds it to ChromaDB.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Save the uploaded file to the pdfs folder
    save_path = f"./pdfs/{file.filename}"
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run it through the ingestion pipeline
    pages = extract_text_from_pdf(save_path)

    if not pages:
        raise HTTPException(status_code=400, detail="Could not extract text from this PDF. It may be scanned or image-based.")

    chunks = chunk_pages(pages)
    embedded_chunks = embed_chunks(chunks)
    store_chunks(embedded_chunks)

    return {
        "message": f"Successfully ingested {file.filename}",
        "pages": len(pages),
        "chunks": len(chunks)
    }