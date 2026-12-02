# Movie Recommendations (OpenAI embeddings)

Type a movie, pick how many recommendations you want, and get the most similar movies from the catalog.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env   # your key; .env is gitignored, never commit it
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

The first start embeds every movie in `movies.csv` (one API call, a fraction of a cent with
`text-embedding-3-small`) and caches the vectors in `embeddings.npy`. Later starts reuse the
cache unless the CSV or model changes.

No key yet? `EMBED_MODE=fake uvicorn app:app --reload` runs with a crude word-overlap
stand-in so you can work on the UI. The recommendations will be much worse. Without a key
and without `EMBED_MODE=fake`, the app refuses to start rather than silently serving fake results.

## Deploy (Render, free)

1. Push the project to GitHub (the `.gitignore` keeps `.venv` and `.env` out).
2. Optional: also commit `embeddings.npy` and `embeddings.meta.json` from a local run so the
   server skips embedding at startup. Without them it embeds the 89 movies once per start
   (a couple of seconds, well under a cent).
3. On render.com: **New → Blueprint**, pick the repo. Render reads `render.yaml` and asks
   for `OPENAI_API_KEY`. Paste it there, never in code.
4. Deploy. You get a URL like `https://movie-recs-xxxx.onrender.com`.

Free services sleep after 15 minutes without traffic and take about a minute to wake up.

**Cost guardrails built in:** title searches never call OpenAI; free-text searches are
capped at 20 per visitor per 10 minutes (`RATE_LIMIT` / `RATE_WINDOW` env vars) and
repeat searches are cached; queries are limited to 200 characters. Also set a monthly
budget limit in your OpenAI dashboard (Settings → Limits).

## How it works

1. Each movie becomes text: `Title (year). Genres: ... . overview`
2. That text is embedded once → one vector per movie (1536 floats)
3. Search a title → take that movie's vector, rank all others by cosine similarity, return top *k*
4. Search text that isn't a title ("sad robot in space") → embed the text itself and rank the same way

## Files

- `app.py`: FastAPI backend (`/api/recommend?q=Inception&k=5`, `/api/titles`)
- `static/index.html`: the search page
- `movies.csv`: catalog (title, year, genres, overview)

## Bigger catalog

Replace `movies.csv` with any CSV that has `title,year,genres,overview` columns (genres
separated by `|`). The TMDB 5000 dataset on Kaggle works after renaming columns.
For more than ~50k movies, swap the numpy dot product for a vector index (FAISS, Chroma, pgvector).

## Options

- `EMBED_MODEL=text-embedding-3-large`: higher quality, about 6x the price
