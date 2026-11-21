"""Retrieval over a tenant's knowledge base (RAG).

BUILD TIME  (python -m vaani.build_index demo_wires)
    data/<tenant>/knowledge.md -> chunks -> embeddings -> data/<tenant>/index.json
    Only new or changed chunks are embedded (content hash), so frequent
    client updates are cheap. The index file is replaced atomically.

CALL TIME  (the lookup_knowledge tool)
    question -> embedding -> dot product vs every chunk -> top results

Prices never belong here: they change daily and live in facts.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from loguru import logger

from vaani.settings import ROOT, settings

EMBED_MODEL = "text-embedding-3-small"
MAX_WORDS = 250          # longer sections are split at blank lines
EMBED_BATCH = 100        # texts per embeddings API request

EmbedFn = Callable[[list[str]], list[list[float]]]

_PRICE_PATTERN = re.compile(r"₹|\bRs\.?\s*\d|\brate\b", re.IGNORECASE)


# ---------------------------------------------------------------- vector maths

def cosine(a: list[float], b: list[float]) -> float:
    """Cosine of the angle between two vectors: 1 same direction, 0 unrelated, -1 opposite."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def normalize(v: list[float]) -> list[float]:
    """Scale a vector to length 1, so cosine(a, b) becomes a plain dot product."""
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------- chunking

@dataclass
class Chunk:
    id: str
    title: str
    text: str

    @property
    def embed_text(self) -> str:
        # The heading is embedded too: it carries the topic word.
        return f"{self.title}\n{self.text}"

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode("utf-8")).hexdigest()[:16]


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "s-" + hashlib.md5(title.encode("utf-8")).hexdigest()[:8]


def _split_long(text: str) -> list[str]:
    """Split text over MAX_WORDS at blank lines, packing paragraphs greedily."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts: list[str] = []
    current: list[str] = []
    words = 0
    for p in paragraphs:
        n = len(p.split())
        if current and words + n > MAX_WORDS:
            parts.append("\n\n".join(current))
            current, words = [], 0
        current.append(p)
        words += n
    if current:
        parts.append("\n\n".join(current))
    return parts


def chunk_markdown(text: str) -> list[Chunk]:
    """One '## heading' section = one chunk. Text before the first '##' is ignored."""
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    seen: set[str] = set()
    for title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            logger.warning(f"knowledge: section '{title}' is empty, skipped")
            continue
        base_id = slugify(title)
        if base_id in seen:
            raise ValueError(f"knowledge: duplicate section heading '{title}'")
        seen.add(base_id)
        if _PRICE_PATTERN.search(body):
            logger.warning(f"knowledge: section '{title}' looks like it contains a price; prices belong in facts.json")

        if len(body.split()) <= MAX_WORDS:
            chunks.append(Chunk(base_id, title, body))
        else:
            parts = _split_long(body)
            for i, part in enumerate(parts, start=1):
                chunks.append(Chunk(f"{base_id}-{i}", title, part))
    return chunks


# ---------------------------------------------------------------- embeddings

def embed_openai(texts: list[str]) -> list[list[float]]:
    """Embed many texts at once (build time; blocking is fine here)."""
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + EMBED_BATCH])
        vectors.extend(d.embedding for d in resp.data)
    return vectors


async def embed_query(text: str) -> list[float]:
    """Embed one question during a call. Async, so it never blocks the audio pipeline."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    resp = await client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


# ---------------------------------------------------------------- index

def _paths(tenant_id: str, root: Path) -> tuple[Path, Path]:
    folder = root / "data" / tenant_id
    return folder / "knowledge.md", folder / "index.json"


def load_index(tenant_id: str, root: Path = ROOT) -> dict | None:
    _, index_path = _paths(tenant_id, root)
    if not index_path.exists():
        return None
    with open(index_path, encoding="utf-8") as f:
        return json.load(f)


def _write_atomic(path: Path, data: dict) -> None:
    """Write to a temp file, then rename over the target: readers never see a half-written file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def build_index(tenant_id: str, embed_fn: EmbedFn = embed_openai, root: Path = ROOT) -> dict:
    """(Re)build data/<tenant>/index.json from knowledge.md, embedding only what changed."""
    kb_path, index_path = _paths(tenant_id, root)
    chunks = chunk_markdown(kb_path.read_text(encoding="utf-8"))

    old = load_index(tenant_id, root)
    reusable: dict[str, list[float]] = {}
    if old and old.get("model") == EMBED_MODEL:
        reusable = {c["hash"]: c["vector"] for c in old["chunks"]}

    to_embed = [c for c in chunks if c.hash not in reusable]
    new_vectors = embed_fn([c.embed_text for c in to_embed]) if to_embed else []
    if len(new_vectors) != len(to_embed):
        raise RuntimeError("embedding call returned the wrong number of vectors")
    fresh = {c.hash: normalize(v) for c, v in zip(to_embed, new_vectors)}

    records = []
    for c in chunks:
        vector = reusable.get(c.hash) or fresh[c.hash]
        records.append({"id": c.id, "title": c.title, "text": c.text, "hash": c.hash, "vector": vector})

    index = {
        "model": EMBED_MODEL,
        "dims": len(records[0]["vector"]) if records else 0,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunks": records,
    }
    _write_atomic(index_path, index)

    reused = len(chunks) - len(to_embed)
    old_count = len(old["chunks"]) if old else 0
    return {"chunks": len(chunks), "embedded": len(to_embed), "reused": reused,
            "removed": max(old_count - reused, 0)}


# ---------------------------------------------------------------- search

def search(index: dict, query_vec: list[float], k: int = 3, min_score: float = 0.3) -> list[dict]:
    """Top-k chunks by cosine similarity, best first, dropping anything below min_score."""
    q = normalize(query_vec)
    scored = [(dot(q, c["vector"]), c) for c in index["chunks"]]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {"id": c["id"], "title": c["title"], "text": c["text"], "score": round(s, 3)}
        for s, c in scored[:k]
        if s >= min_score
    ]


def knowledge_answer(index: dict, query_vec: list[float], k: int = 3,
                     min_score: float = 0.3, max_chars: int = 600) -> dict:
    """What the lookup_knowledge tool returns to the LLM: found + short results, or not_found."""
    hits = search(index, query_vec, k=k, min_score=min_score)
    results, used = [], 0
    for h in hits:
        if results and used + len(h["text"]) > max_chars:
            break
        results.append({"id": h["id"], "title": h["title"], "text": h["text"], "score": h["score"]})
        used += len(h["text"])
    if not results:
        return {"status": "not_found"}
    return {"status": "found", "results": results}
