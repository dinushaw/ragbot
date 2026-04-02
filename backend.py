from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import ollama
from openai import OpenAI as _OpenAI
from sentence_transformers import SentenceTransformer
import chromadb
import os
import uuid
import json
import sqlite3
from datetime import datetime, timedelta
from jose import jwt, JWTError
from passlib.context import CryptContext
from ddgs import DDGS
import threading
from bs4 import BeautifulSoup

app = FastAPI()

# --- Indexing state ---
index_status = {
    "running": False,
    "progress": "",
    "last_result": "",
    "last_run": None,
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Auth config ---
SECRET_KEY = os.getenv("JWT_SECRET", "ragbot-local-secret-change-me")
ALGORITHM = "HS256"
TOKEN_EXPIRE_DAYS = 30
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def hash_password(password: str) -> str:
    return pwd_context.hash(password.encode("utf-8")[:72].decode("utf-8", errors="ignore"))

def verify_password(password: str, hashed: str) -> bool:
    return pwd_context.verify(password.encode("utf-8")[:72].decode("utf-8", errors="ignore"), hashed)


# --- SQLite setup ---
def get_db():
    conn = sqlite3.connect("ragbot.db", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db():
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            username     TEXT UNIQUE NOT NULL,
            password     TEXT NOT NULL,
            display_name TEXT DEFAULT '',
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS conversations (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL REFERENCES users(id),
            title      TEXT NOT NULL DEFAULT 'New conversation',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS messages (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role            TEXT NOT NULL,
            content         TEXT NOT NULL,
            created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS user_settings (
            user_id       INTEGER PRIMARY KEY REFERENCES users(id),
            default_model TEXT DEFAULT '',
            show_excerpts INTEGER DEFAULT 0,
            web_search    INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS data_sources (
            name        TEXT PRIMARY KEY,
            label       TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            docs_folder TEXT NOT NULL DEFAULT '',
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS user_source_permissions (
            user_id     INTEGER NOT NULL REFERENCES users(id),
            source_name TEXT NOT NULL REFERENCES data_sources(name),
            PRIMARY KEY (user_id, source_name)
        );
        CREATE TABLE IF NOT EXISTS user_active_sources (
            user_id     INTEGER NOT NULL REFERENCES users(id),
            source_name TEXT NOT NULL REFERENCES data_sources(name),
            PRIMARY KEY (user_id, source_name)
        );
    """)
    # Migration: add display_name column if missing (existing DBs)
    try:
        db.execute("ALTER TABLE users ADD COLUMN display_name TEXT DEFAULT ''")
    except Exception:
        pass
    # Migration: add is_admin column if missing
    try:
        db.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0")
    except Exception:
        pass
    # Seed: ensure default source exists and migrate "docs" collection
    existing = db.execute("SELECT name FROM data_sources WHERE name = 'cloud_docs'").fetchone()
    if not existing:
        docs_folder = os.getenv("DOCS_FOLDER", "./my_docs")
        db.execute("INSERT OR IGNORE INTO data_sources (name, label, description, docs_folder) VALUES (?, ?, ?, ?)",
                   ("cloud_docs", "Cloud Documentation", "Melbourne Research Cloud documentation", docs_folder))
        # Grant all existing users access to cloud_docs
        users = db.execute("SELECT id FROM users").fetchall()
        for u in users:
            db.execute("INSERT OR IGNORE INTO user_source_permissions (user_id, source_name) VALUES (?, ?)", (u["id"], "cloud_docs"))
            db.execute("INSERT OR IGNORE INTO user_active_sources (user_id, source_name) VALUES (?, ?)", (u["id"], "cloud_docs"))
        # Make first user admin
        db.execute("UPDATE users SET is_admin = 1 WHERE id = (SELECT MIN(id) FROM users)")
        db.commit()
    db.close()

init_db()

# Migrate ChromaDB: rename "docs" to "cloud_docs" if needed
try:
    old_col = chroma_client.get_collection("docs")
    # Check if cloud_docs already exists
    try:
        chroma_client.get_collection("cloud_docs")
    except Exception:
        # Migrate data from "docs" to "cloud_docs"
        print("Migrating 'docs' collection to 'cloud_docs'...")
        new_col = chroma_client.create_collection("cloud_docs")
        data = old_col.get(include=["documents", "embeddings", "metadatas"])
        if data["ids"]:
            batch = 500
            for i in range(0, len(data["ids"]), batch):
                new_col.add(
                    ids=data["ids"][i:i+batch],
                    documents=data["documents"][i:i+batch],
                    embeddings=data["embeddings"][i:i+batch],
                    metadatas=data["metadatas"][i:i+batch],
                )
        print(f"Migrated {len(data['ids'])} chunks to 'cloud_docs'.")
    chroma_client.delete_collection("docs")
except Exception:
    pass  # "docs" collection doesn't exist


# --- Auth helpers ---
def create_token(user_id: int, username: str) -> str:
    expire = datetime.utcnow() + timedelta(days=TOKEN_EXPIRE_DAYS)
    return jwt.encode({"sub": str(user_id), "username": username, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)

async def get_current_user(request: Request) -> dict:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = auth[7:]
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return {"id": int(payload["sub"]), "username": payload["username"]}
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    db = get_db()
    row = db.execute("SELECT is_admin FROM users WHERE id = ?", (user["id"],)).fetchone()
    db.close()
    if not row or not row["is_admin"]:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user

def get_user_active_sources(user_id: int) -> list[str]:
    db = get_db()
    rows = db.execute("""
        SELECT a.source_name FROM user_active_sources a
        INNER JOIN user_source_permissions p
          ON a.user_id = p.user_id AND a.source_name = p.source_name
        WHERE a.user_id = ?
    """, (user_id,)).fetchall()
    db.close()
    return [r["source_name"] for r in rows]


# --- Load models and DB on startup ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./doc_index")

def load_source_collections() -> dict:
    db = get_db()
    sources = db.execute("SELECT name FROM data_sources").fetchall()
    db.close()
    cols = {}
    for s in sources:
        try:
            col = chroma_client.get_collection(s["name"])
            cols[s["name"]] = col
            print(f"  Source '{s['name']}': {col.count()} chunks")
        except Exception:
            cols[s["name"]] = None
            print(f"  Source '{s['name']}': not indexed yet")
    return cols

print("Loading data sources...")
source_collections = load_source_collections()

corrections = chroma_client.get_or_create_collection("corrections")
print(f"Corrections store: {corrections.count()} entries.")

active_model = os.getenv("OLLAMA_MODEL", "deepseek-r1")

# --- LLM Backend: "ollama" or "mlx" ---
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama" or "mlx"
MLX_URL = os.getenv("MLX_URL", "http://localhost:8800/v1")
mlx_client = _OpenAI(base_url=MLX_URL, api_key="none") if LLM_BACKEND == "mlx" else None

print(f"LLM backend: {LLM_BACKEND}" + (f" ({MLX_URL})" if LLM_BACKEND == "mlx" else ""))


def llm_stream(model: str, messages: list[dict]):
    """Yields token strings from the active LLM backend."""
    if LLM_BACKEND == "mlx":
        stream = mlx_client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token
    else:
        stream = ollama.chat(model=model, messages=messages, stream=True)
        for chunk in stream:
            token = chunk.message.content
            if token:
                yield token


def llm_list_models() -> list[str]:
    """Returns list of available model names."""
    if LLM_BACKEND == "mlx":
        try:
            resp = mlx_client.models.list()
            return [m.id for m in resp.data]
        except Exception:
            return [active_model]
    else:
        models = ollama.list()
        return [m.model for m in models.models]


# --- Request/response models ---
class AuthRequest(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    question: str
    conversation_id: Optional[int] = None
    model: Optional[str] = None
    web_search: bool = False

class FeedbackRequest(BaseModel):
    question: str
    wrong_answer: str
    correction: str

class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    username: Optional[str] = None

class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str

class SettingsUpdateRequest(BaseModel):
    default_model: Optional[str] = None
    show_excerpts: Optional[bool] = None
    web_search: Optional[bool] = None


# --- RAG helpers ---
DOC_DISTANCE_THRESHOLD = 1.2  # above this, docs are considered low-relevance

def retrieve(question: str, source_names: list[str], top_k: int = 6) -> tuple[list[str], list[float]]:
    """Return (chunks, distances) from the user's active source collections."""
    vec = embedder.encode([question]).tolist()
    all_docs, all_distances = [], []
    for name in source_names:
        col = source_collections.get(name)
        if col is None or col.count() == 0:
            continue
        n = min(top_k, col.count())
        results = col.query(query_embeddings=vec, n_results=n)
        for doc, dist in zip(results["documents"][0], results["distances"][0]):
            all_docs.append(doc)
            all_distances.append(dist)
    # Sort by distance, take top_k
    if not all_docs:
        return [], []
    paired = sorted(zip(all_distances, all_docs))[:top_k]
    distances, docs = zip(*paired)
    return list(docs), list(distances)

def retrieve_corrections(question: str, top_k: int = 3) -> list[str]:
    if corrections.count() == 0:
        return []
    vec = embedder.encode([question]).tolist()
    results = corrections.query(query_embeddings=vec, n_results=min(top_k, corrections.count()))
    docs = results["documents"][0]
    distances = results["distances"][0] if "distances" in results else []
    filtered = []
    for i, doc in enumerate(docs):
        if i < len(distances) and distances[i] > 1.5:
            continue
        filtered.append(doc)
    return filtered


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web via DuckDuckGo. Returns list of {title, url, body}."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except Exception as e:
        print(f"Web search error: {e}")
        return []


def docs_are_weak(distances: list[float]) -> bool:
    """Return True if the top doc results are all above the relevance threshold."""
    if not distances:
        return True
    # Check if the best (lowest) distance is still above threshold
    return min(distances) > DOC_DISTANCE_THRESHOLD


def build_messages(question: str, history: list[dict], chunks: list[str],
                   correction_chunks: list[str], web_results: list[dict] = None) -> list[dict]:
    context = "\n\n---\n\n".join(chunks) if chunks else "No documentation indexed yet."

    corrections_block = ""
    if correction_chunks:
        corrections_block = (
            "\n\nIMPORTANT — USER CORRECTIONS (these override the documentation if they conflict):\n"
            + "\n\n---\n\n".join(correction_chunks)
        )

    web_block = ""
    if web_results:
        web_snippets = []
        for r in web_results:
            web_snippets.append(f"[{r.get('title', '')}]({r.get('href', '')})\n{r.get('body', '')}")
        web_block = (
            "\n\nWEB SEARCH RESULTS (use these if the documentation excerpts above don't answer the question):\n"
            + "\n\n---\n\n".join(web_snippets)
        )

    if web_results:
        system = (
        "You are a technical support assistant for the Melbourne Research Cloud (MRC) platform.\n"
        "Answer the user's question using ALL available sources below: documentation excerpts, "
        "user corrections, AND web search results.\n"
        "If user corrections are provided, they take priority over the documentation.\n"
        "When the documentation excerpts don't contain the answer, USE THE WEB SEARCH RESULTS to answer.\n"
        "When using web results, briefly note that the information comes from the web.\n"
        "Be specific and step-by-step where possible.\n"
        "Only say you couldn't find an answer if NONE of the sources (docs, corrections, or web) are helpful.\n\n"
        f"DOCUMENTATION EXCERPTS:\n{context}"
        f"{corrections_block}"
        f"{web_block}"
        )
    else:
        system = (
        "You are a technical support assistant for the Melbourne Research Cloud (MRC) platform.\n"
        "Answer the user's question using ONLY the documentation excerpts below.\n"
        "If user corrections are provided, they take priority over the documentation.\n"
        "Be specific and step-by-step where possible.\n"
        "If the exact answer is not in the excerpts, say: "
        "'I couldn't find that in the documentation — please contact support by <a href='https://uomservicehub.service\\-now.com/esc?id=sc_cat_item&sys_id=b40cf9e287d94a940e600fa30cbb3516'>submiting a ticket</a>'\n"
        "Do not guess or use outside knowledge.\n\n"
        f"DOCUMENTATION EXCERPTS:\n{context}"
        f"{corrections_block}"
        )
    messages = [{"role": "system", "content": system}]
    for msg in history[-8:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})
    return messages


# --- Auth endpoints ---
@app.post("/auth/register")
async def register(req: AuthRequest):
    db = get_db()
    existing = db.execute("SELECT id FROM users WHERE username = ?", (req.username,)).fetchone()
    if existing:
        db.close()
        raise HTTPException(status_code=409, detail="Username already taken")
    hashed = hash_password(req.password)
    cursor = db.execute("INSERT INTO users (username, password) VALUES (?, ?)", (req.username, hashed))
    user_id = cursor.lastrowid
    # Grant access to all existing sources by default
    sources = db.execute("SELECT name FROM data_sources").fetchall()
    for s in sources:
        db.execute("INSERT OR IGNORE INTO user_source_permissions (user_id, source_name) VALUES (?, ?)", (user_id, s["name"]))
        db.execute("INSERT OR IGNORE INTO user_active_sources (user_id, source_name) VALUES (?, ?)", (user_id, s["name"]))
    db.commit()
    db.close()
    return {"token": create_token(user_id, req.username), "username": req.username}

@app.post("/auth/login")
async def login(req: AuthRequest):
    db = get_db()
    row = db.execute("SELECT id, password FROM users WHERE username = ?", (req.username,)).fetchone()
    db.close()
    if not row or not verify_password(req.password, row["password"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"token": create_token(row["id"], req.username), "username": req.username}


# --- Conversation endpoints ---
@app.get("/conversations")
async def list_conversations(user: dict = Depends(get_current_user)):
    db = get_db()
    rows = db.execute(
        "SELECT id, title, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
        (user["id"],)
    ).fetchall()
    db.close()
    return {"conversations": [dict(r) for r in rows]}

@app.post("/conversations")
async def create_conversation(user: dict = Depends(get_current_user)):
    db = get_db()
    cursor = db.execute(
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (user["id"], "New conversation")
    )
    db.commit()
    cid = cursor.lastrowid
    db.close()
    return {"id": cid, "title": "New conversation"}

@app.get("/conversations/{cid}")
async def get_conversation(cid: int, user: dict = Depends(get_current_user)):
    db = get_db()
    conv = db.execute("SELECT id, title, user_id FROM conversations WHERE id = ?", (cid,)).fetchone()
    if not conv or conv["user_id"] != user["id"]:
        db.close()
        raise HTTPException(status_code=404, detail="Conversation not found")
    rows = db.execute(
        "SELECT role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
        (cid,)
    ).fetchall()
    db.close()
    return {"id": cid, "title": conv["title"], "messages": [dict(r) for r in rows]}

@app.delete("/conversations/{cid}")
async def delete_conversation(cid: int, user: dict = Depends(get_current_user)):
    db = get_db()
    conv = db.execute("SELECT user_id FROM conversations WHERE id = ?", (cid,)).fetchone()
    if not conv or conv["user_id"] != user["id"]:
        db.close()
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.execute("DELETE FROM messages WHERE conversation_id = ?", (cid,))
    db.execute("DELETE FROM conversations WHERE id = ?", (cid,))
    db.commit()
    db.close()
    return {"status": "deleted"}


# --- Chat endpoint (streaming via SSE) ---
@app.post("/chat")
async def chat(req: ChatRequest, user: dict = Depends(get_current_user)):
    global active_model
    model = req.model or active_model
    if req.model:
        active_model = req.model

    db = get_db()

    # Resolve or create conversation
    cid = req.conversation_id
    if cid:
        conv = db.execute("SELECT user_id FROM conversations WHERE id = ?", (cid,)).fetchone()
        if not conv or conv["user_id"] != user["id"]:
            db.close()
            raise HTTPException(status_code=404, detail="Conversation not found")
    else:
        title = req.question[:60] + ("..." if len(req.question) > 60 else "")
        cursor = db.execute(
            "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
            (user["id"], title)
        )
        db.commit()
        cid = cursor.lastrowid

    # Load history from DB
    rows = db.execute(
        "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
        (cid,)
    ).fetchall()
    history = [{"role": r["role"], "content": r["content"]} for r in rows]
    db.close()

    # RAG — query user's active sources
    active_sources = get_user_active_sources(user["id"])
    chunks, distances = retrieve(req.question, active_sources)
    correction_chunks = retrieve_corrections(req.question)

    # Debug logging
    print(f"[DEBUG] web_search toggle: {req.web_search}")
    print(f"[DEBUG] distances: {distances}")
    print(f"[DEBUG] docs_are_weak: {docs_are_weak(distances)}")

    # Web search fallback: triggered if enabled AND docs are weak
    web_results = []
    used_web_search = False
    if req.web_search and docs_are_weak(distances):
        web_results = web_search(req.question)
        used_web_search = bool(web_results)
        print(f"[DEBUG] web search triggered, got {len(web_results)} results")

    llm_messages = build_messages(req.question, history, chunks, correction_chunks, web_results)

    # Send metadata event first, then stream tokens, then persist
    def generate():
        # First event: metadata (sources, conversation_id, model)
        meta = {
            "type": "meta",
            "sources": chunks,
            "corrections_used": len(correction_chunks),
            "model": model,
            "conversation_id": cid,
            "web_search_used": used_web_search,
            "web_results": [{"title": r.get("title", ""), "url": r.get("href", "")} for r in web_results] if web_results else [],
        }
        yield f"data: {json.dumps(meta)}\n\n"

        # Stream tokens from LLM
        full_answer = []
        try:
            for token in llm_stream(model, llm_messages):
                full_answer.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"
            return

        # Done event
        answer = "".join(full_answer)
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

        # Persist messages to DB after streaming completes
        db2 = get_db()
        now = datetime.utcnow().isoformat()
        db2.execute("INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
                    (cid, "user", req.question))
        db2.execute("INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
                    (cid, "assistant", answer))
        db2.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, cid))
        db2.commit()
        db2.close()

    return StreamingResponse(generate(), media_type="text/event-stream")


# --- Profile endpoints ---
@app.get("/profile")
async def get_profile(user: dict = Depends(get_current_user)):
    db = get_db()
    row = db.execute("SELECT username, display_name, created_at FROM users WHERE id = ?", (user["id"],)).fetchone()
    db.close()
    return {"username": row["username"], "display_name": row["display_name"] or "", "created_at": row["created_at"]}

@app.put("/profile")
async def update_profile(req: ProfileUpdateRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    if req.username is not None:
        existing = db.execute("SELECT id FROM users WHERE username = ? AND id != ?", (req.username, user["id"])).fetchone()
        if existing:
            db.close()
            raise HTTPException(status_code=409, detail="Username already taken")
        db.execute("UPDATE users SET username = ? WHERE id = ?", (req.username, user["id"]))
    if req.display_name is not None:
        db.execute("UPDATE users SET display_name = ? WHERE id = ?", (req.display_name, user["id"]))
    db.commit()
    row = db.execute("SELECT username, display_name FROM users WHERE id = ?", (user["id"],)).fetchone()
    db.close()
    # Issue a new token with updated username
    new_token = create_token(user["id"], row["username"])
    return {"username": row["username"], "display_name": row["display_name"] or "", "token": new_token}

@app.put("/profile/password")
async def change_password(req: PasswordChangeRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    row = db.execute("SELECT password FROM users WHERE id = ?", (user["id"],)).fetchone()
    if not verify_password(req.current_password, row["password"]):
        db.close()
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    hashed = hash_password(req.new_password)
    db.execute("UPDATE users SET password = ? WHERE id = ?", (hashed, user["id"]))
    db.commit()
    db.close()
    return {"status": "password_changed"}


# --- Settings endpoints ---
@app.get("/settings")
async def get_settings(user: dict = Depends(get_current_user)):
    db = get_db()
    row = db.execute("SELECT * FROM user_settings WHERE user_id = ?", (user["id"],)).fetchone()
    db.close()
    if row:
        return {"default_model": row["default_model"], "show_excerpts": bool(row["show_excerpts"]), "web_search": bool(row["web_search"])}
    return {"default_model": "", "show_excerpts": False, "web_search": False}

@app.put("/settings")
async def update_settings(req: SettingsUpdateRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    existing = db.execute("SELECT user_id FROM user_settings WHERE user_id = ?", (user["id"],)).fetchone()
    if not existing:
        db.execute("INSERT INTO user_settings (user_id) VALUES (?)", (user["id"],))
        db.commit()
    if req.default_model is not None:
        db.execute("UPDATE user_settings SET default_model = ? WHERE user_id = ?", (req.default_model, user["id"]))
    if req.show_excerpts is not None:
        db.execute("UPDATE user_settings SET show_excerpts = ? WHERE user_id = ?", (int(req.show_excerpts), user["id"]))
    if req.web_search is not None:
        db.execute("UPDATE user_settings SET web_search = ? WHERE user_id = ?", (int(req.web_search), user["id"]))
    db.commit()
    row = db.execute("SELECT * FROM user_settings WHERE user_id = ?", (user["id"],)).fetchone()
    db.close()
    return {"default_model": row["default_model"], "show_excerpts": bool(row["show_excerpts"]), "web_search": bool(row["web_search"])}


# --- Feedback ---
@app.post("/feedback")
async def feedback(req: FeedbackRequest, user: dict = Depends(get_current_user)):
    doc = (
        f"Q: {req.question}\n"
        f"Wrong answer: {req.wrong_answer}\n"
        f"Correction: {req.correction}"
    )
    vec = embedder.encode([doc]).tolist()
    corrections.add(
        ids=[str(uuid.uuid4())],
        documents=[doc],
        embeddings=vec,
    )
    return {"status": "saved", "total_corrections": corrections.count()}


# --- Indexing ---
DOCS_FOLDER = os.getenv("DOCS_FOLDER", "./my_docs")
INDEX_CHUNK_SIZE = 1000
INDEX_CHUNK_OVERLAP = 50

def _parse_html_page(filepath: str):
    """Extract title and clean text from a Confluence HTML export page."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "html.parser")
    content_div = (
        soup.find("div", id="main-content") or
        soup.find("div", id="content") or
        soup.find("article") or
        soup.body
    )
    if not content_div:
        return None
    for tag in content_div.find_all(["nav", "footer", "script", "style", "div", "span"],
                                     class_=["breadcrumb-section", "page-metadata", "footer-body", "noprint"]):
        tag.decompose()
    text = content_div.get_text(separator="\n", strip=True)
    if not text:
        return None
    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text().split(" - ")[0].strip()
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 else os.path.basename(filepath)
    return {"title": title, "text": text, "file": os.path.basename(filepath)}

def _chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + INDEX_CHUNK_SIZE].strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        start += INDEX_CHUNK_SIZE - INDEX_CHUNK_OVERLAP
    return chunks

MAX_ROWS_PER_SHEET = 200  # Beyond this, summarize instead of listing all rows

def _parse_excel(filepath: str) -> list[dict]:
    """Parse an Excel file into text chunks per sheet, preserving tabular structure."""
    import pandas as pd
    pages = []
    try:
        xls = pd.ExcelFile(filepath, engine="openpyxl")
    except Exception:
        return []
    filename = os.path.basename(filepath)
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name)
        except Exception:
            continue
        # Drop fully empty columns and rows
        df = df.dropna(axis=1, how="all")
        df = df.dropna(axis=0, how="all")
        if df.empty:
            continue

        lines = [f"Source: {filename} | Sheet: {sheet_name}"]
        lines.append(f"Columns: {', '.join(str(c) for c in df.columns)}")
        lines.append(f"Total rows: {len(df)}")
        lines.append("")

        if len(df) <= MAX_ROWS_PER_SHEET:
            # Small sheet: output all rows as key-value pairs
            for _, row in df.iterrows():
                row_parts = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
                if row_parts:
                    lines.append(" | ".join(row_parts))
        else:
            # Large sheet: output summary stats + first/last rows
            lines.append("(Large dataset — showing summary, first 20 rows, and last 10 rows)")
            lines.append("")
            # Numeric summary
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            if numeric_cols:
                lines.append("--- Numeric Summary ---")
                for col in numeric_cols:
                    s = df[col]
                    lines.append(f"{col}: min={s.min()}, max={s.max()}, mean={s.mean():.4f}, latest={s.iloc[-1]}")
                lines.append("")
            # Date range if present
            date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
            for col in date_cols:
                lines.append(f"{col} range: {df[col].min()} to {df[col].max()}")
            lines.append("")
            # First 20 rows
            lines.append("--- First 20 rows ---")
            for _, row in df.head(20).iterrows():
                row_parts = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
                if row_parts:
                    lines.append(" | ".join(row_parts))
            lines.append("")
            # Last 10 rows
            lines.append("--- Last 10 rows ---")
            for _, row in df.tail(10).iterrows():
                row_parts = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
                if row_parts:
                    lines.append(" | ".join(row_parts))

        text = "\n".join(lines)
        pages.append({"title": f"{filename} - {sheet_name}", "text": text, "file": filename})
    return pages

def _parse_csv(filepath: str) -> Optional[dict]:
    """Parse a CSV file into text."""
    import pandas as pd
    try:
        df = pd.read_csv(filepath, encoding="utf-8", errors="ignore")
    except Exception:
        return None
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if df.empty:
        return None
    filename = os.path.basename(filepath)
    lines = [f"Source: {filename}"]
    lines.append(f"Columns: {', '.join(str(c) for c in df.columns)}")
    lines.append("")
    for _, row in df.iterrows():
        row_parts = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
        if row_parts:
            lines.append(" | ".join(row_parts))
    return {"title": filename, "text": "\n".join(lines), "file": filename}

def _run_indexing(source_name: str, folder: str):
    """Run indexing for a specific source in a background thread."""
    global source_collections
    index_status["running"] = True
    index_status["progress"] = f"Scanning {source_name}..."
    index_status["last_result"] = ""

    try:
        supported_text = (".md", ".txt", ".rst")
        supported_excel = (".xlsx", ".xls")
        skip_html = {"index.html", "search.html"}
        all_chunks, all_ids, all_metadata = [], [], []
        chunk_num = 0
        file_count = 0

        for root, _, files in os.walk(folder):
            for name in sorted(files):
                filepath = os.path.join(root, name)
                if name.endswith(".html") and name not in skip_html:
                    page = _parse_html_page(filepath)
                    if not page:
                        continue
                    chunks = _chunk_text(page["text"])
                    for chunk in chunks:
                        all_chunks.append(chunk)
                        all_ids.append(f"chunk_{chunk_num}")
                        all_metadata.append({"source": page["title"], "file": page["file"]})
                        chunk_num += 1
                    file_count += 1
                elif name.endswith(supported_excel):
                    pages = _parse_excel(filepath)
                    for page in pages:
                        chunks = _chunk_text(page["text"])
                        for chunk in chunks:
                            all_chunks.append(chunk)
                            all_ids.append(f"chunk_{chunk_num}")
                            all_metadata.append({"source": page["title"], "file": page["file"]})
                            chunk_num += 1
                    if pages:
                        file_count += 1
                        print(f"  [Excel] {name}: {len(pages)} sheets")
                elif name.endswith(".csv"):
                    page = _parse_csv(filepath)
                    if page:
                        chunks = _chunk_text(page["text"])
                        for chunk in chunks:
                            all_chunks.append(chunk)
                            all_ids.append(f"chunk_{chunk_num}")
                            all_metadata.append({"source": page["title"], "file": page["file"]})
                            chunk_num += 1
                        file_count += 1
                        print(f"  [CSV] {name}: {len(chunks)} chunks")
                elif name.endswith(supported_text):
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    chunks = _chunk_text(text)
                    rel_path = os.path.relpath(filepath, folder)
                    for chunk in chunks:
                        all_chunks.append(chunk)
                        all_ids.append(f"chunk_{chunk_num}")
                        all_metadata.append({"source": rel_path})
                        chunk_num += 1
                    file_count += 1

        if not all_chunks:
            index_status["progress"] = "Done"
            index_status["last_result"] = f"No supported files found in {folder}"
            index_status["running"] = False
            return

        index_status["progress"] = f"Embedding {len(all_chunks)} chunks from {file_count} files..."
        embeddings_list = embedder.encode(all_chunks, show_progress_bar=False).tolist()

        index_status["progress"] = "Storing in database..."
        try:
            chroma_client.delete_collection(source_name)
        except Exception:
            pass
        new_collection = chroma_client.create_collection(source_name)

        batch_size = 500
        for i in range(0, len(all_chunks), batch_size):
            new_collection.add(
                documents=all_chunks[i:i+batch_size],
                embeddings=embeddings_list[i:i+batch_size],
                ids=all_ids[i:i+batch_size],
                metadatas=all_metadata[i:i+batch_size],
            )

        source_collections[source_name] = new_collection
        index_status["progress"] = "Done"
        index_status["last_result"] = f"Indexed {len(all_chunks)} chunks from {file_count} files into '{source_name}'"
        index_status["last_run"] = datetime.utcnow().isoformat()
        print(f"[Indexing] Complete: {len(all_chunks)} chunks from {file_count} files -> {source_name}")

    except Exception as e:
        index_status["progress"] = "Error"
        index_status["last_result"] = str(e)
        print(f"[Indexing] Error: {e}")
    finally:
        index_status["running"] = False

class IndexRequest(BaseModel):
    source_name: str

@app.post("/index/start")
async def start_indexing(req: IndexRequest, user: dict = Depends(require_admin)):
    if index_status["running"]:
        raise HTTPException(status_code=409, detail="Indexing already in progress")
    db = get_db()
    source = db.execute("SELECT docs_folder FROM data_sources WHERE name = ?", (req.source_name,)).fetchone()
    db.close()
    if not source:
        raise HTTPException(status_code=404, detail=f"Source '{req.source_name}' not found")
    folder = source["docs_folder"]
    if not os.path.isdir(folder):
        raise HTTPException(status_code=400, detail=f"Docs folder not found: {folder}")
    thread = threading.Thread(target=_run_indexing, args=(req.source_name, folder), daemon=True)
    thread.start()
    return {"status": "started", "source": req.source_name, "folder": folder}

@app.get("/index/status")
async def get_index_status(user: dict = Depends(get_current_user)):
    return index_status


# --- User source settings ---
@app.get("/settings/sources")
async def get_user_sources(user: dict = Depends(get_current_user)):
    db = get_db()
    permitted = db.execute("""
        SELECT ds.name, ds.label, ds.description,
               CASE WHEN a.source_name IS NOT NULL THEN 1 ELSE 0 END AS active
        FROM user_source_permissions p
        JOIN data_sources ds ON ds.name = p.source_name
        LEFT JOIN user_active_sources a ON a.user_id = p.user_id AND a.source_name = p.source_name
        WHERE p.user_id = ?
    """, (user["id"],)).fetchall()
    db.close()
    sources = []
    for r in permitted:
        col = source_collections.get(r["name"])
        chunks = col.count() if col else 0
        sources.append({"name": r["name"], "label": r["label"], "description": r["description"],
                        "active": bool(r["active"]), "chunks": chunks})
    return {"sources": sources}

class UpdateActiveSources(BaseModel):
    active_sources: list[str]

@app.put("/settings/sources")
async def update_user_sources(req: UpdateActiveSources, user: dict = Depends(get_current_user)):
    db = get_db()
    # Validate all requested sources are permitted
    permitted = [r["source_name"] for r in db.execute(
        "SELECT source_name FROM user_source_permissions WHERE user_id = ?", (user["id"],)
    ).fetchall()]
    invalid = set(req.active_sources) - set(permitted)
    if invalid:
        db.close()
        raise HTTPException(status_code=400, detail=f"Not permitted: {', '.join(invalid)}")
    db.execute("DELETE FROM user_active_sources WHERE user_id = ?", (user["id"],))
    for name in req.active_sources:
        db.execute("INSERT INTO user_active_sources (user_id, source_name) VALUES (?, ?)", (user["id"], name))
    db.commit()
    db.close()
    return {"status": "saved", "active_sources": req.active_sources}


# --- Admin endpoints ---
class CreateSource(BaseModel):
    name: str
    label: str = ""
    description: str = ""
    docs_folder: str = ""

@app.get("/admin/sources")
async def admin_list_sources(user: dict = Depends(require_admin)):
    db = get_db()
    rows = db.execute("SELECT * FROM data_sources ORDER BY name").fetchall()
    db.close()
    sources = []
    for r in rows:
        col = source_collections.get(r["name"])
        chunks = col.count() if col else 0
        sources.append({**dict(r), "chunks": chunks})
    return {"sources": sources}

@app.post("/admin/sources")
async def admin_create_source(req: CreateSource, user: dict = Depends(require_admin)):
    db = get_db()
    try:
        db.execute("INSERT INTO data_sources (name, label, description, docs_folder) VALUES (?, ?, ?, ?)",
                   (req.name, req.label, req.description, req.docs_folder))
        db.commit()
    except Exception:
        db.close()
        raise HTTPException(status_code=409, detail="Source name already exists")
    # Initialize empty collection
    source_collections[req.name] = None
    db.close()
    return {"status": "created", "name": req.name}

@app.delete("/admin/sources/{name}")
async def admin_delete_source(name: str, user: dict = Depends(require_admin)):
    db = get_db()
    source = db.execute("SELECT name FROM data_sources WHERE name = ?", (name,)).fetchone()
    if not source:
        db.close()
        raise HTTPException(status_code=404, detail="Source not found")
    db.execute("DELETE FROM user_active_sources WHERE source_name = ?", (name,))
    db.execute("DELETE FROM user_source_permissions WHERE source_name = ?", (name,))
    db.execute("DELETE FROM data_sources WHERE name = ?", (name,))
    db.commit()
    db.close()
    try:
        chroma_client.delete_collection(name)
    except Exception:
        pass
    source_collections.pop(name, None)
    return {"status": "deleted"}

@app.get("/admin/users")
async def admin_list_users(user: dict = Depends(require_admin)):
    db = get_db()
    users = db.execute("SELECT id, username, display_name, is_admin, created_at FROM users ORDER BY id").fetchall()
    result = []
    for u in users:
        perms = [r["source_name"] for r in db.execute(
            "SELECT source_name FROM user_source_permissions WHERE user_id = ?", (u["id"],)
        ).fetchall()]
        result.append({**dict(u), "permitted_sources": perms})
    db.close()
    return {"users": result}

class UpdateUserSources(BaseModel):
    permitted_sources: list[str]

@app.put("/admin/users/{user_id}/sources")
async def admin_update_user_sources(user_id: int, req: UpdateUserSources, user: dict = Depends(require_admin)):
    db = get_db()
    target = db.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
    if not target:
        db.close()
        raise HTTPException(status_code=404, detail="User not found")
    db.execute("DELETE FROM user_source_permissions WHERE user_id = ?", (user_id,))
    db.execute("DELETE FROM user_active_sources WHERE user_id = ?", (user_id,))
    for name in req.permitted_sources:
        db.execute("INSERT INTO user_source_permissions (user_id, source_name) VALUES (?, ?)", (user_id, name))
        db.execute("INSERT INTO user_active_sources (user_id, source_name) VALUES (?, ?)", (user_id, name))
    db.commit()
    db.close()
    return {"status": "saved"}

@app.get("/admin/check")
async def admin_check(user: dict = Depends(get_current_user)):
    db = get_db()
    row = db.execute("SELECT is_admin FROM users WHERE id = ?", (user["id"],)).fetchone()
    db.close()
    return {"is_admin": bool(row and row["is_admin"])}


# --- Info endpoints (no auth) ---
@app.get("/models")
async def list_models():
    try:
        return {"models": llm_list_models(), "backend": LLM_BACKEND}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not list models: {e}")

@app.get("/status")
async def status():
    total_chunks = sum(col.count() for col in source_collections.values() if col)
    return {
        "indexed_chunks": total_chunks,
        "model": active_model,
        "corrections": corrections.count(),
        "sources": len(source_collections),
    }

# Serve frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
