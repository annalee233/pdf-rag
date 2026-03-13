from embedder import embed_text
from vector_store import query_collection


def retrieve(query: str, n_results: int = 5) -> list[dict]:
    """
    Takes a plain text query, embeds it, and returns the
    top n most relevant chunks with their text and metadata.
    """
    query_embedding = embed_text(query)
    results = query_collection(query_embedding, n_results=n_results)
    return results


if __name__ == "__main__":
    test_queries = [
        "What is multi-head attention?",
        "How does DeepSeek handle reasoning?",
        "What optimizer was used for training?"
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        results = retrieve(query)
        for r in results:
            print(f"\nSource: {r['source']} | Page: {r['page']}")
            print(f"Text: {r['text'][:200]}")