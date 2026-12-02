"""
Movie recommendations with OpenAI embeddings.

How it works
1. Every movie in movies.csv becomes one text string ("Title (year). Genres: ... . overview").
2. Each string is embedded once with OpenAI and cached in embeddings.npy.
3. When the user searches a movie, we take its vector and rank every other movie
   by cosine similarity. The top-k are the recommendations.
4. If the search text isn't a known title (e.g. "sad robot in space"), we embed the
   text itself and search with that vector instead.

Run:  OPENAI_API_KEY=sk-... uvicorn app:app --reload
Offline test without a key:  EMBED_MODE=fake uvicorn app:app --reload

Commit embeddings.npy + embeddings.meta.json: the server then loads them at startup
and never re-embeds the catalog. Only free-text searches call OpenAI (rate-limited, cached).
"""
# Load OPENAI_API_KEY from a local .env file (on Render it comes from the dashboard instead).
# Must run before anything reads the environment.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
import csv
import difflib
import hashlib
import json
import os
import re
from pathlib import Path

import time
from collections import OrderedDict, defaultdict, deque

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

ROOT = Path(__file__).parent
CSV_PATH = ROOT / "movies.csv"
CACHE_VECS = ROOT / "embeddings.npy"
CACHE_META = ROOT / "embeddings.meta.json"
MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
FAKE = os.getenv("EMBED_MODE") == "fake"
if not FAKE and not os.getenv("OPENAI_API_KEY"):
    raise SystemExit(
        "OPENAI_API_KEY is not set. Export it, or run with EMBED_MODE=fake to test without a key."
    )
MAX_K = 20
MAX_QUERY_CHARS = 200

# Public-demo guardrails: free-text searches call OpenAI, so cap them per visitor.
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "20"))  # free-text searches...
RATE_WINDOW = int(os.getenv("RATE_WINDOW", "600"))  # ...per this many seconds, per IP
_hits: dict[str, deque] = defaultdict(deque)
_query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()  # repeat searches cost nothing
_QUERY_CACHE_SIZE = 1000


# ---------- embeddings ----------
def _fake_embed(texts: list[str], dim: int = 512) -> np.ndarray:
    """Hashed bag-of-words. Only for testing the app without an API key."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            if len(w) > 2:
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    return out


def embed(texts: list[str]) -> np.ndarray:
    if FAKE:
        vecs = _fake_embed(texts)
    else:
        from openai import OpenAI

        client = OpenAI(timeout=15)  # reads OPENAI_API_KEY from the environment
        vecs = []
        for i in range(0, len(texts), 500):  # batch to stay under request limits
            resp = client.embeddings.create(model=MODEL, input=texts[i : i + 500])
            vecs.extend(d.embedding for d in resp.data)
        vecs = np.array(vecs, dtype=np.float32)
    # normalize so a dot product == cosine similarity
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-9, None)


# ---------- catalog + index ----------
def movie_text(m: dict) -> str:
    genres = m["genres"].replace("|", ", ")
    return f'{m["title"]} ({m["year"]}). Genres: {genres}. {m["overview"]}'


def load_index():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        movies = list(csv.DictReader(f))
    texts = [movie_text(m) for m in movies]
    fingerprint = hashlib.sha256(
        json.dumps([MODEL if not FAKE else "fake", texts]).encode()
    ).hexdigest()

    if CACHE_VECS.exists() and CACHE_META.exists():
        if json.loads(CACHE_META.read_text()).get("fingerprint") == fingerprint:
            return movies, np.load(CACHE_VECS)

    print(f"Embedding {len(texts)} movies with {'FAKE embedder' if FAKE else MODEL}...")
    vecs = embed(texts)
    np.save(CACHE_VECS, vecs)
    CACHE_META.write_text(json.dumps({"fingerprint": fingerprint}))
    return movies, vecs


MOVIES, VECS = load_index()
TITLES_LOWER = [m["title"].lower() for m in MOVIES]


def find_movie(q: str):
    q = q.strip().lower()
    if q in TITLES_LOWER:
        return TITLES_LOWER.index(q)
    close = difflib.get_close_matches(q, TITLES_LOWER, n=1, cutoff=0.8)
    return TITLES_LOWER.index(close[0]) if close else None


def client_ip(request: Request) -> str:
    # Render and most hosts sit behind a proxy that puts the real IP first in this header
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def check_rate_limit(ip: str) -> None:
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many free-text searches. Try again in a few minutes, or search a movie title.")
    q.append(now)


def embed_query(text: str) -> np.ndarray:
    key = text.strip().lower()
    if key in _query_cache:
        _query_cache.move_to_end(key)
        return _query_cache[key]
    vec = embed([text])[0]
    _query_cache[key] = vec
    if len(_query_cache) > _QUERY_CACHE_SIZE:
        _query_cache.popitem(last=False)
    return vec


# ---------- API ----------
app = FastAPI(title="Movie Recs")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/titles")
def titles():
    return [m["title"] for m in MOVIES]


@app.get("/healthz")
def healthz():
    return {"ok": True, "movies": len(MOVIES)}


@app.get("/api/recommend")
def recommend(
    request: Request,
    q: str = Query(..., min_length=1, max_length=MAX_QUERY_CHARS),
    k: int = Query(5, ge=1, le=MAX_K),
):
    idx = find_movie(q)
    if idx is not None:  # known title: reuse its stored vector, no API call
        query_vec, mode, matched = VECS[idx], "title", MOVIES[idx]["title"]
    else:  # free text: one embedding call, rate-limited and cached
        if q.strip().lower() not in _query_cache:
            check_rate_limit(client_ip(request))
        try:
            query_vec = embed_query(q)
        except Exception:
            raise HTTPException(503, "The embedding service is unavailable right now. Try a movie title instead.")
        mode, matched = "text", None

    scores = VECS @ query_vec
    if idx is not None:
        scores[idx] = -np.inf  # don't recommend the movie itself
    top = np.argsort(-scores)[:k]
    if not len(top):
        raise HTTPException(404, "No movies in catalog")

    return {
        "query": q,
        "mode": mode,  # "title" = matched a known movie, "text" = free-text search
        "matched": matched,
        "embedder": "fake" if FAKE else MODEL,
        "results": [
            {
                "title": MOVIES[i]["title"],
                "year": MOVIES[i]["year"],
                "genres": MOVIES[i]["genres"].split("|"),
                "overview": MOVIES[i]["overview"],
                "score": round(float(scores[i]), 4),
            }
            for i in top
        ],
    }
