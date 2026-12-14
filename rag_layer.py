"""Step 2 - RAG layer: embeddings + FAISS for policies, past tickets, case histories."""
import glob
import os
import re

import faiss
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
DATA = f'{BASE}/data'
ART = f'{BASE}/artifacts'
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_encoder = None
_store = {}


# ------------------------------------------------------------ embeddings
def get_encoder() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(EMBED_MODEL)
    return _encoder


def embed(texts) -> np.ndarray:
    """Return L2-normalised float32 embeddings (inner product = cosine)."""
    vectors = get_encoder().encode(list(texts), normalize_embeddings=True,
                                   show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")


# ------------------------------------------------------------ data loading
def load_policy_chunks() -> list[dict]:
    """Split every *_policy.txt file into one chunk per numbered section."""
    chunks = []
    for path in sorted(glob.glob(f"{DATA}/*_policy.txt")):
        file_name = os.path.basename(path)
        with open(path, encoding="utf-8") as file:
            text = file.read()
        title = text.splitlines()[0].strip()
        for section in re.split(r"\n(?=\d+\. [A-Z])", text):
            match = re.match(r"(\d+)\. ([^\n]+)\n?(.*)", section, flags=re.S)
            if not match:
                continue                      # skips the title/version header
            number, heading, body = match.groups()
            chunks.append({
                "source_file": file_name,
                "policy_title": title,
                "section": int(number),
                "heading": heading.strip(),
                "text": f"{title} | Section {number}: {heading.strip()}\n{body.strip()}",
            })
    return chunks


def load_ticket_records() -> list[dict]:
    """Past tickets: the query is embedded, the resolution is returned."""
    df = pd.read_csv(f"{DATA}/01_support_tickets.csv").fillna("")
    keep = ["ticket_id", "category", "sub_category", "query_text",
            "resolution_text", "risk_level", "escalated", "resolution_time_minutes"]
    return df[keep].to_dict("records")


def load_case_records() -> list[dict]:
    """Case histories: curated QA pairs with policy reference and next action."""
    df = pd.read_json(f"{DATA}/04_qa_pairs.json").fillna("")
    keep = ["id", "category", "question", "answer", "policy_ref",
            "risk_level", "suggested_action"]
    return df[keep].to_dict("records")


# ------------------------------------------------------------ build + save
def _build_and_save(kind: str, records: list[dict], texts: list[str]) -> None:
    """Embed texts, build a FAISS index and save index + records to Drive."""
    vectors = embed(texts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    os.makedirs(ART, exist_ok=True)
    faiss.write_index(index, f"{ART}/{kind}_faiss.index")
    joblib.dump(records, f"{ART}/{kind}_data.pkl")
    print(f"{kind}: {index.ntotal} vectors, dimension {vectors.shape[1]}")


def build_all() -> None:
    """Build and save the policy, tickets and cases indexes."""
    policies = load_policy_chunks()
    _build_and_save("policy", policies, [c["text"] for c in policies])
    tickets = load_ticket_records()
    _build_and_save("tickets", tickets, [t["query_text"] for t in tickets])
    cases = load_case_records()
    _build_and_save("cases", cases, [c["question"] for c in cases])
    _store.clear()


# ------------------------------------------------------------ retrieval
def _load(kind: str):
    """Load (and cache) one saved index and its records."""
    if kind not in _store:
        try:
            index = faiss.read_index(f"{ART}/{kind}_faiss.index")
            records = joblib.load(f"{ART}/{kind}_data.pkl")
        except (FileNotFoundError, RuntimeError) as error:
            raise RuntimeError(f"Index '{kind}' not found. Run build_all() first.") from error
        _store[kind] = (index, records)
    return _store[kind]


def search(kind: str, query: str, k: int = 3) -> list[dict]:
    """Return the top-k records for a query, each with a cosine 'score'."""
    index, records = _load(kind)
    scores, ids = index.search(embed([query]), k)
    results = []
    for score, record_id in zip(scores[0], ids[0]):
        if record_id < 0:
            continue
        item = dict(records[record_id])
        item["score"] = round(float(score), 3)
        results.append(item)
    return results


def retrieve_context(query: str, k: int = 3) -> dict:
    """Retrieve policies, similar past tickets and similar cases."""
    return {
        "policies": search("policy", query, k),
        "tickets": search("tickets", query, k),
        "cases": search("cases", query, k),
    }
