"""
Indexes a Confluence HTML export into ChromaDB.

How to export from Confluence:
  Space Settings -> Manage Space -> Export Space -> HTML -> Normal Export

Usage:
  python index_confluence_html.py ./confluence_export
"""
import os
import sys
from typing import Optional
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import chromadb

CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 50


def parse_page(filepath: str) -> Optional[dict]:
    """Extract title and clean text from a Confluence HTML export page."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "html.parser")

    # Confluence export wraps content in #main-content
    content_div = (
        soup.find("div", id="main-content") or
        soup.find("div", id="content")      or
        soup.find("article")                or
        soup.body
    )
    if not content_div:
        return None

    # Remove nav, breadcrumbs, footer noise
    for tag in content_div.find_all(["nav", "footer", "script", "style",
                                      "div", "span"],
                                     class_=["breadcrumb-section",
                                             "page-metadata",
                                             "footer-body",
                                             "noprint"]):
        tag.decompose()

    text = content_div.get_text(separator="\n", strip=True)
    if not text:
        return None

    title = ""
    title_tag = soup.find("title")
    if title_tag:
        # Confluence titles are usually "Page Title - Space Name"
        title = title_tag.get_text().split(" - ")[0].strip()
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 else os.path.basename(filepath)

    return {"title": title, "text": text, "file": os.path.basename(filepath)}


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE].strip()
        if len(chunk) > 40:   # skip tiny trailing fragments
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def find_html_files(export_folder: str) -> list[str]:
    """Find all HTML page files, skipping Confluence's index/nav pages."""
    skip = {"index.html", "search.html"}
    html_files = []
    for root, _, files in os.walk(export_folder):
        for name in sorted(files):
            if name.endswith(".html") and name not in skip:
                html_files.append(os.path.join(root, name))
    return html_files


def index_export(export_folder: str):
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path="./doc_index")
    try:
        client.delete_collection("docs")
    except Exception:
        pass
    collection = client.create_collection("docs")

    print(f"Scanning {export_folder} for HTML files...")
    html_files = find_html_files(export_folder)
    print(f"Found {len(html_files)} pages.\n")

    if not html_files:
        print("No HTML files found. Make sure you're pointing at the export folder.")
        return

    all_chunks, all_ids, all_metadata = [], [], []
    chunk_num  = 0
    skipped    = 0

    for filepath in html_files:
        page = parse_page(filepath)
        if not page:
            skipped += 1
            continue

        chunks = chunk_text(page["text"])
        if not chunks:
            skipped += 1
            continue

        for chunk in chunks:
            all_chunks.append(chunk)
            all_ids.append(f"chunk_{chunk_num}")
            all_metadata.append({
                "source": page["title"],
                "file":   page["file"],
            })
            chunk_num += 1

        print(f"  {page['title']}: {len(chunks)} chunks")

    print(f"\n{skipped} files skipped (empty or nav pages)")
    print(f"Embedding {len(all_chunks)} chunks — this may take a minute...")
    embeddings = embedder.encode(all_chunks, show_progress_bar=True).tolist()

    print("Storing in ChromaDB...")
    batch_size = 500
    for i in range(0, len(all_chunks), batch_size):
        collection.add(
            documents=all_chunks[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            ids=all_ids[i:i+batch_size],
            metadatas=all_metadata[i:i+batch_size],
        )

    print(f"\nDone. Indexed {len(all_chunks)} chunks from {len(html_files) - skipped} pages.")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "./confluence_export"
    if not os.path.isdir(folder):
        print(f"Error: '{folder}' is not a directory.")
        sys.exit(1)
    index_export(folder)