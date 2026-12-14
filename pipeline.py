"""Step 6 - Pipeline: joins NLP, risk, RAG, response and action layers."""
import time
from functools import lru_cache

import joblib

from action_layer import suggest_actions
from nlp_layer import INTENT_MODEL_PATH, SENTIMENT_MODEL_PATH, analyze_query
from rag_layer import retrieve_context
from response_layer import generate_response
from risk_layer import RISK_CATEGORY, combine_risk, predict_risk, score_transaction


@lru_cache(maxsize=1)
def _intent_model():
    """Load the intent pickle once."""
    return joblib.load(INTENT_MODEL_PATH)


@lru_cache(maxsize=1)
def _sentiment_model():
    """Load the sentiment pickle once (None if it was never trained)."""
    try:
        return joblib.load(SENTIMENT_MODEL_PATH)
    except FileNotFoundError:
        return None


def warm_up() -> None:
    """Load every model and index so the first user query is fast."""
    _intent_model()
    _sentiment_model()
    retrieve_context("warm up", k=1)


def process_query(query: str, use_llm: bool = False, transaction: dict | None = None,
                  top_k: int = 3) -> dict:
    """Run the full workflow for one customer message."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Please enter a customer query.")
    started = time.time()

    nlp = analyze_query(query, _intent_model(), _sentiment_model())
    risk = predict_risk(query, nlp["intent"])

    tx_risk = score_transaction(transaction) if transaction else None
    final_level = combine_risk(risk, tx_risk)
    if final_level != risk["risk_level"]:
        risk["reasons"].append(
            f"transaction model raised risk to {final_level} "
            f"(fraud probability {tx_risk['fraud_probability']:.0%})")
    risk["risk_level"] = final_level
    risk["risk_category"] = RISK_CATEGORY[final_level]

    ctx = retrieve_context(query, k=top_k)
    reply = generate_response(query, nlp, ctx, use_llm=use_llm)
    plan = suggest_actions(query, nlp, risk, ctx)

    return {"query": query, "nlp": nlp, "risk": risk, "tx_risk": tx_risk,
            "response": reply["response"], "mode": reply["mode"],
            "sources": reply["sources"], "plan": plan, "context": ctx,
            "seconds": round(time.time() - started, 2)}
