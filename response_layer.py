"""Step 3 - Response generation: grounded, context-aware replies from retrieved data."""
import os
import re

from nlp_layer import analyze_query
from rag_layer import retrieve_context

LLM_MODEL = "claude-haiku-5-5"      # or "claude-sonnet-5-5" for higher quality
MIN_CASE_SCORE = 0.45               # below this, a past case is not trusted as a match

SYSTEM_PROMPT = """You are a bank customer-support assistant.
Rules:
1. Answer ONLY from the CONTEXT provided. If the context does not cover something, say a
   support agent will follow up. Never invent amounts, timelines, rates or policy rules.
2. Be empathetic and concise (3-6 sentences). If the customer reports fraud, treat them as a victim.
3. Never ask the customer to share an OTP, PIN, CVV or password. If relevant, remind them the bank never asks for these.
4. Give clear next steps the customer can take.
5. Mention the policy section you relied on, like (Fraud Handling Policy, Section 3).
6. Do not mention 'context', 'tickets' or 'retrieved data' in the reply."""

UNSAFE_PATTERN = re.compile(
    r"\b(please|kindly|you (must|should|need to))\s+(share|send|provide|tell|give)\b[^.]*"
    r"\b(otp|pin|cvv|password)\b", re.I)


# ------------------------------------------------------------ context
def format_context(ctx: dict, max_policies=3, max_tickets=2, max_cases=2) -> str:
    """Turn retrieved records into a labelled text block for the prompt."""
    parts = ["POLICY EXCERPTS:"]
    for p in ctx["policies"][:max_policies]:
        parts.append(f"[{p['source_file']} Section {p['section']}]\n{p['text']}")
    parts.append("\nSIMILAR RESOLVED CASES:")
    for c in ctx["cases"][:max_cases]:
        if c["score"] >= MIN_CASE_SCORE:
            parts.append(f"Q: {c['question']}\nA: {c['answer']}\n"
                         f"(risk: {c['risk_level']}, action: {c['suggested_action']})")
    parts.append("\nSIMILAR PAST TICKETS:")
    for t in ctx["tickets"][:max_tickets]:
        if t["score"] >= MIN_CASE_SCORE:
            parts.append(f"Customer: {t['query_text']}\nResolution: {t['resolution_text']}")
    return "\n".join(parts)


def source_list(ctx: dict) -> list[str]:
    """Human-readable citations for the UI."""
    sources = [f"{p['policy_title']} - Section {p['section']}: {p['heading']}"
               for p in ctx["policies"][:3]]
    sources += [f"Case {c['id']} ({c['policy_ref']})" for c in ctx["cases"][:2]
                if c["score"] >= MIN_CASE_SCORE]
    return sources


# ------------------------------------------------------------ LLM mode
def generate_with_llm(query: str, nlp: dict, ctx: dict) -> str | None:
    """Ask the LLM for a grounded reply. Returns None on any failure."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        user_message = (
            f"CUSTOMER MESSAGE:\n{query}\n\n"
            f"DETECTED INTENT: {nlp['intent']} | URGENCY: {nlp['urgency']} | "
            f"FRUSTRATED: {nlp['frustrated']}\n\n"
            f"CONTEXT:\n{format_context(ctx)}\n\nWrite the reply to the customer."
        )
        response = client.messages.create(
            model=LLM_MODEL, max_tokens=500, temperature=0.2,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text.strip()
    except Exception as error:          # API, network or key problems -> fall back
        print(f"[LLM unavailable, using template mode] {type(error).__name__}: {error}")
        return None


# ------------------------------------------------------------ template mode
def generate_template(query: str, nlp: dict, ctx: dict) -> str:
    """Build a reply only from retrieved data (no LLM, no hallucination)."""
    opening = ""
    if nlp["intent"] == "Fraud" or nlp["frustrated"]:
        opening = ("I'm sorry you're dealing with this - we understand how stressful it is, "
                   "and we'll help you right away. ")

    best_case = next((c for c in ctx["cases"] if c["score"] >= MIN_CASE_SCORE), None)
    best_ticket = next((t for t in ctx["tickets"] if t["score"] >= MIN_CASE_SCORE
                        and t["resolution_text"]), None)

    if best_case:
        body = best_case["answer"]
    elif best_ticket:
        body = best_ticket["resolution_text"]
    elif ctx["policies"]:
        body = ("Based on our policy: " + ctx["policies"][0]["text"].split("\n", 1)[-1][:400])
    else:
        body = "A support agent will review your request and follow up shortly."

    citation = ""
    if ctx["policies"]:
        top = ctx["policies"][0]
        citation = f" (Reference: {top['policy_title']}, Section {top['section']})"
    return f"{opening}{body}{citation}"


# ------------------------------------------------------------ safety + main
def is_safe(reply: str) -> bool:
    """Reject replies that ask the customer for OTP/PIN/CVV/password."""
    return not UNSAFE_PATTERN.search(reply)


def generate_response(query: str, nlp: dict | None = None, ctx: dict | None = None,
                      use_llm: bool = True) -> dict:
    """Full Step 3: NLP + retrieval -> grounded reply with sources."""
    nlp = nlp or analyze_query(query)
    ctx = ctx or retrieve_context(query, k=3)

    reply, mode = None, "template"
    if use_llm:
        reply = generate_with_llm(query, nlp, ctx)
        if reply and is_safe(reply):
            mode = "llm"
        else:
            reply = None
    if reply is None:
        reply = generate_template(query, nlp, ctx)

    return {"response": reply, "mode": mode, "sources": source_list(ctx), "nlp": nlp}
