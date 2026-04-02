"""
Run this script whenever your documentation changes.
Usage: python index_docs.py ./my_docs
"""
import os
import sys
from sentence_transformers import SentenceTransformer
import chromadb

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SUPPORTED_EXTENSIONS = (".md", ".txt", ".rst")


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if c]


def collect_files(folder: str) -> list[tuple[str, str]]:
    """Return list of (filepath, text) for all supported files."""
    results = []
    for root, _, files in os.walk(folder):
        for filename in sorted(files):
            if filename.endswith(SUPPORTED_EXTENSIONS):
                path = os.path.join(root, filename)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    results.append((path, f.read()))
    return results


def index_docs(docs_folder: str):
    print(f"Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print(f"Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path="./doc_index")

    # Wipe and recreate the collection for a clean re-index
    try:
        client.delete_collection("docs")
    except Exception:
        pass
    collection = client.create_collection("docs")

    print(f"Scanning {docs_folder}...")
    files = collect_files(docs_folder)
    if not files:
        print("No supported files found. Supported: .md .txt .rst")
        return

    all_chunks = []
    all_ids = []
    all_metadata = []
    chunk_num = 0

    for path, text in files:
        chunks = chunk_text(text)
        rel_path = os.path.relpath(path, docs_folder)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_ids.append(f"chunk_{chunk_num}")
            all_metadata.append({"source": rel_path})
            chunk_num += 1
        print(f"  {rel_path}: {len(chunks)} chunks")

    print(f"\nEmbedding {len(all_chunks)} chunks (this may take a minute)...")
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

    print(f"\nDone. Indexed {len(all_chunks)} chunks from {len(files)} files.")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "./my_docs"
    if not os.path.isdir(folder):
        print(f"Error: '{folder}' is not a directory.")
        sys.exit(1)
    index_docs(folder)
