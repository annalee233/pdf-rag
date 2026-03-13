# 📄 PDF RAG Assistant

A Retrieval-Augmented Generation (RAG) application that extracts information from PDF documents and generates AI-powered responses with source citations. Built from scratch without high-level abstractions like LangChain, demonstrating a clear understanding of the underlying RAG mechanics.

**Live App:** https://annalee233.github.io/pdf-rag  
**Backend API:** https://web-production-0a4ac.up.railway.app/docs

---

## Architecture
```
PDFs → PyMuPDF Parser → Chunker → OpenAI Embedder → ChromaDB
                                                         ↓
User Question → OpenAI Embedder → ChromaDB Query → Top 5 Chunks
                                                         ↓
                                            GPT-4o-mini → Answer with Citations
```

### Pipeline Overview
1. **Ingestion** — PDFs are parsed page by page, split into overlapping chunks, embedded using OpenAI, and stored in ChromaDB with metadata (source filename, page number)
2. **Retrieval** — The user's question is embedded and compared against stored chunk vectors using cosine similarity. The top 5 most relevant chunks are returned.
3. **Generation** — Retrieved chunks are passed to GPT-4o-mini with a structured prompt instructing it to answer only from the provided context and cite sources inline.

---

## Tech Stack

| Component | Tool | Reason |
|---|---|---|
| PDF Parsing | PyMuPDF | Superior text extraction on complex academic PDFs with multi-column layouts and equations |
| Embeddings | OpenAI text-embedding-3-small | Cost efficient, high quality, 1536 dimensions |
| Vector Database | ChromaDB | Lightweight, local, persistent, simple Python client |
| LLM | GPT-4o-mini | Fast and cost efficient for retrieval-grounded question answering |
| Backend | FastAPI | Modern, clean Python API framework with automatic docs |
| Frontend | Vanilla HTML/CSS/JS | Simple, no build tools needed, easy to deploy |
| Backend Hosting | Railway | Simple GitHub-connected deployment with environment variable support |
| Frontend Hosting | GitHub Pages | Free static site hosting, zero configuration |

---

## Project Structure
```
/pdf-rag
    /pdfs
        Attention_is_All_You_Need.pdf
        DeepSeek_R1.pdf
    /chroma_db
    pdf_parser.py       # Extract text and metadata from PDFs
    chunker.py          # Split pages into overlapping chunks
    embedder.py         # Generate embeddings via OpenAI API
    vector_store.py     # ChromaDB storage and similarity search
    retriever.py        # Query pipeline combining embedder and vector store
    llm_client.py       # LLM prompt construction and answer generation
    main.py             # FastAPI backend with ingestion on startup
    index.html          # Frontend chat interface
    requirements.txt
    Procfile
```

---

## Features

- 📄 Upload and query multiple PDF documents simultaneously
- 💬 Natural language question answering grounded in document content
- 📎 Inline citations showing source document and page number
- 🔍 Expandable source passages showing the exact text used
- ⚠️ Graceful handling when context is insufficient to answer a question
- 🚀 Automatic ingestion pipeline runs on first server startup

---

## Design Decisions

**Chunking strategy** — Text is split into 500 word chunks with a 50 word overlap. Overlap prevents ideas from being cut across chunk boundaries. Chunk size is a tunable hyperparameter — smaller chunks (200-300 words) would improve retrieval precision for specific technical details at the cost of more API calls. This would be the first thing to tune given more time.

**Low temperature (0.2)** — Keeps the LLM focused and factual rather than creative. In a RAG system the main risk is hallucination, so a low temperature anchors the model closely to the retrieved context.

**No LangChain** — Built from scratch as required, which also means every component is fully understandable and debuggable. High level abstractions can obscure what's actually happening in the retrieval and generation steps.

**GPT-4o-mini over GPT-4o** — Since the LLM is only summarising and citing retrieved chunks rather than reasoning from scratch, a smaller model is sufficient and significantly cheaper.

**ChromaDB with persistent storage** — The vector database is saved to disk so ingestion only runs once on first startup, not on every server restart. This keeps response times fast after initial deployment.

---

## Sample Queries

Try asking:
- "What is multi-head attention?"
- "How does DeepSeek handle reasoning?"
- "What are the key differences between DeepSeek-R1 and DeepSeek-R1-Zero?"
- "What training data was used for the Transformer model?"

---

## Running Locally

**1. Clone the repo**
```bash
git clone https://github.com/annalee233/pdf-rag
cd pdf-rag
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your OpenAI API key**

Create a `.env` file in the root folder:
```
OPENAI_API_KEY=sk-your-key-here
```

**4. Add your PDFs**

Place PDF files in the `/pdfs` folder.

**5. Start the backend**
```bash
uvicorn main:app --reload
```

The ingestion pipeline runs automatically on first startup.

**6. Open the frontend**
```bash
python -m http.server 3000
```

Visit `http://localhost:3000`

---

## Author

Anna Lee