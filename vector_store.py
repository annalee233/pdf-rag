import chromadb
import os

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_chunks"


def get_collection():
    """
    Creates (or loads if it already exists) a persistent ChromaDB collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"heuristic": "cosine"}
    )
    return collection


def store_chunks(embedded_chunks: list[dict]):
    """
    Stores all embedded chunks in ChromaDB with their metadata.
    """
    collection = get_collection()

    # Check if collection already has data
    existing = collection.count()
    if existing > 0:
        print(f"Collection already contains {existing} chunks, skipping ingestion.")
        return

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(embedded_chunks):
        ids.append(str(i))
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        metadatas.append({
            "source": chunk["source"],
            "page": chunk["page"]
        })

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Stored {len(embedded_chunks)} chunks in ChromaDB.")


def query_collection(query_embedding: list[float], n_results: int = 5) -> list[dict]:
    """
    Takes a query embedding and returns the top n most similar chunks
    with their text and metadata.
    """
    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    # Reformat into a clean list of dicts
    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"]
        })

    return chunks


if __name__ == "__main__":
    from pdf_parser import load_pdfs_from_folder
    from chunker import chunk_pages
    from embedder import embed_chunks

    pages = load_pdfs_from_folder("./pdfs")
    chunks = chunk_pages(pages)
    embedded_chunks = embed_chunks(chunks)

    store_chunks(embedded_chunks)

    # Test a query
    from embedder import embed_text
    test_query = "What is multi-head attention?"
    query_embedding = embed_text(test_query)
    results = query_collection(query_embedding)

    print(f"\n--- Top results for: '{test_query}' ---")
    for r in results:
        print(f"\nSource: {r['source']} | Page: {r['page']}")
        print(f"Text preview: {r['text'][:200]}")
