import fitz
import os


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Opens a PDF and returns a list of pages,
    each with text, source filename, and page number.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        # Clean up common ligature issues in academic PDFs
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")

        if text.strip():
            pages.append({
                "text": text,
                "source": os.path.basename(pdf_path),
                "page": page_num + 1
            })
        else:
            print(f"Warning: page {page_num + 1} of {pdf_path} has no extractable text (may be scanned)")

    doc.close()
    return pages


def load_pdfs_from_folder(folder_path: str) -> list[dict]:
    """
    Loops over all PDFs in a folder and extracts text from each.
    Returns a combined list of page dicts across all documents.
    """
    all_pages = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            print(f"Processing: {filename}")
            pages = extract_text_from_pdf(full_path)
            all_pages.extend(pages)
            print(f"  → Extracted {len(pages)} pages")

    print(f"\nTotal pages extracted across all PDFs: {len(all_pages)}")
    return all_pages


# Quick test — only runs when you execute this file directly
if __name__ == "__main__":
    pages = load_pdfs_from_folder("./pdfs")

    if pages:
        print("\n--- Sample output (first page) ---")
        print(f"Source: {pages[0]['source']}")
        print(f"Page:   {pages[0]['page']}")
        print(f"Text preview:\n{pages[0]['text'][:300]}")