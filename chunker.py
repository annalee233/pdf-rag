def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Takes a list of page dicts and splits each page's text into
    overlapping chunks. Preserves source and page metadata.
    """
    chunks = []

    for page in pages:
        text = page["text"]
        words = text.split()

        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append({
                "text": chunk_text,
                "source": page["source"],
                "page": page["page"]
            })

            # Move forward by chunk_size minus overlap
            start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    from pdf_parser import load_pdfs_from_folder

    pages = load_pdfs_from_folder("./pdfs")
    chunks = chunk_pages(pages)

    print(f"Total pages:  {len(pages)}")
    print(f"Total chunks: {len(chunks)}")

    print("\n--- Sample chunk ---")
    print(f"Source: {chunks[10]['source']}")
    print(f"Page:   {chunks[10]['page']}")
    print(f"Text preview:\n{chunks[10]['text'][:300]}")