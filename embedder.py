import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"


def embed_text(text: str) -> list[float]:
    """
    Takes a single string and returns its embedding vector.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Takes a list of chunk dicts and adds an embedding to each one.
    Returns the same list with an 'embedding' key added.
    """
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        print(f"Embedding chunk {i + 1}/{total}...")
        chunk["embedding"] = embed_text(chunk["text"])

    return chunks


if __name__ == "__main__":
    from pdf_parser import load_pdfs_from_folder
    from chunker import chunk_pages

    pages = load_pdfs_from_folder("./pdfs")
    chunks = chunk_pages(pages)
    embedded_chunks = embed_chunks(chunks)

    print(f"\nTotal chunks embedded: {len(embedded_chunks)}")
    print(f"Embedding vector length: {len(embedded_chunks[0]['embedding'])}")
    print(f"First few values: {embedded_chunks[0]['embedding'][:5]}")
