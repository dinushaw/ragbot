# Cloud Docs Assistant

A RAG-powered chatbot for your cloud documentation. Runs entirely locally.

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Ollama and pull a model
Download Ollama from https://ollama.com, then:
```bash
ollama pull mistral
```

### 3. Index your documentation
Put your .md / .txt / .rst files in a folder, then run:
```bash
python index_docs.py ./my_docs
```

Re-run this any time your docs change.

### 4. Start the server
```bash
uvicorn backend:app --reload --port 8000
```

### 5. Open the UI
Visit http://localhost:8000 in your browser.

## Configuration

To use a different Ollama model:
```bash
OLLAMA_MODEL=llama3 uvicorn backend:app --reload --port 8000
```

## Project structure
```
ragbot/
  backend.py        # FastAPI server + RAG logic
  index_docs.py     # Run once to index your docs
  requirements.txt
  frontend/
    index.html      # Browser UI
  doc_index/        # Created by index_docs.py (ChromaDB)
  my_docs/          # Put your documentation files here
```
