import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

LLM_MODEL = "gpt-4o-mini"


def build_prompt(query: str, chunks: list[dict]) -> str:
    """
    Builds the prompt by formatting retrieved chunks as numbered
    context blocks, each labelled with their source and page.
    """
    context_blocks = []

    for i, chunk in enumerate(chunks):
        block = f"""[{i+1}] Source: {chunk['source']} | Page: {chunk['page']}
{chunk['text']}"""
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    prompt = f"""You are an expert assistant that answers questions about research papers.
You will be given a question and a set of context passages extracted from PDF documents.

Rules:
- Answer ONLY using the information in the context passages below
- Every claim you make must be followed by a citation in the format [Source: filename, Page: X]
- If the context does not contain enough information to answer the question, say so clearly
- Do not make up or infer information that is not explicitly in the context
- Be concise but thorough

Context:
{context}

Question: {query}

Answer:"""

    return prompt


def generate_answer(query: str, chunks: list[dict]) -> dict:
    """
    Takes a query and retrieved chunks, calls the LLM, and returns
    the answer along with the source chunks used.
    """
    if not chunks:
        return {
            "answer": "I could not find any relevant information in the provided documents.",
            "sources": []
        }

    prompt = build_prompt(query, chunks)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    # Deduplicate sources for the citation list
    seen = set()
    sources = []
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"]
            })

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    from retriever import retrieve

    test_queries = [
        "What is multi-head attention?",
        "How does DeepSeek handle reasoning?",
        "What optimizer was used for training?"
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)

        chunks = retrieve(query)
        result = generate_answer(query, chunks)

        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nSources used:")
        for s in result['sources']:
            print(f"  - {s['source']} | Page {s['page']}")
