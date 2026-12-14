"""Step 6 - Streamlit dashboard: query input, response, risk indicator."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Banking Support AI", page_icon="🏦", layout="wide")

RISK_STYLE = {"High": ("#d32f2f", "⚠️ HIGH RISK"),
              "Medium": ("#f57c00", "🟠 MEDIUM RISK"),
              "Low": ("#2e7d32", "🟢 LOW RISK")}
SAMPLES = ["", "I see a transaction of ₹10,000 I didn't make",
           "Someone used my OTP to transfer ₹75,000",
           "Multiple small transactions are showing up that I didn't make",
           "My Aadhaar name and bank name don't match",
           "My video KYC keeps failing",
           "I lost my job. Can I pause my loan EMIs?",
           "What is the minimum CIBIL score for a personal loan?",
           "I'm locked out of my net banking"]


@st.cache_resource(show_spinner="Loading models and indexes (first run only)...")
def load_pipeline():
    """Import the pipeline and warm up all models once."""
    import pipeline
    pipeline.warm_up()
    return pipeline


@st.cache_data
def load_tickets() -> pd.DataFrame:
    """Past tickets for the explorer tab."""
    return pd.read_csv(BASE_DIR / "data" / "01_support_tickets.csv")


def risk_banner(level: str, category: str) -> None:
    """Big coloured risk indicator."""
    colour, label = RISK_STYLE[level]
    st.markdown(
        f"<div style='background:{colour};color:white;padding:14px 18px;"
        f"border-radius:8px;font-size:22px;font-weight:600'>"
        f"{label} &rarr; {category}</div>", unsafe_allow_html=True)


def sidebar_settings() -> dict:
    """Sidebar controls; returns the chosen settings."""
    st.sidebar.header("Settings")
    use_llm = st.sidebar.toggle("Use LLM for the reply", value=False,
                                help="Off = template reply built only from retrieved data.")
    if use_llm:
        key = st.sidebar.text_input("Anthropic API key", type="password")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    top_k = st.sidebar.slider("Documents to retrieve", 1, 5, 3)

    transaction = None
    with st.sidebar.expander("Add transaction details (optional)"):
        if st.checkbox("Score a transaction"):
            transaction = {
                "amount_inr": st.number_input("Amount (INR)", 0.0, 10_000_000.0, 10_000.0, 500.0),
                "hour_of_day": st.slider("Hour of day", 0, 23, 14),
                "transaction_type": st.selectbox(
                    "Type", ["UPI", "Debit Card", "Credit Card", "Net Banking", "ATM"]),
                "is_international": st.selectbox("International", ["No", "Yes"]),
                "velocity_flag": st.selectbox("Velocity flag", ["No", "Yes"]),
                "geo_anomaly_flag": st.selectbox("Geo anomaly", ["No", "Yes"]),
                "high_amount_flag": st.selectbox("High amount", ["No", "Yes"]),
            }
    return {"use_llm": use_llm, "top_k": top_k, "transaction": transaction}


def show_result(result: dict) -> None:
    """Render one processed query."""
    risk, nlp, plan = result["risk"], result["nlp"], result["plan"]
    risk_banner(risk["risk_level"], risk["risk_category"])
    st.caption("Why: " + "; ".join(risk["reasons"]))
    if result["tx_risk"]:
        st.info(f"Transaction fraud probability: {result['tx_risk']['fraud_probability']:.0%} "
                f"({result['tx_risk']['risk_level']})")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Intent", nlp["intent"], f"{nlp['confidence']:.0%} confidence")
    col2.metric("Urgency", nlp["urgency"])
    col3.metric("Emotion", str(nlp.get("emotion", "n/a")))
    col4.metric("Escalate to", plan["escalation"]["level"])

    st.subheader("Suggested response")
    st.write(result["response"])
    st.caption(f"Mode: {result['mode']} | {result['seconds']}s")

    st.subheader("Next actions")
    actions = pd.DataFrame([{"Priority": f"P{a['priority']}", "Action": a["label"],
                             "Due": a["due"], "Policy": a["policy"]} for a in plan["actions"]])
    st.dataframe(actions, hide_index=True, use_container_width=True)
    if plan["documents"]:
        st.markdown("**Documents to request:**\n" + "\n".join(f"- {d}" for d in plan["documents"]))
    if plan["similar_case_action"]:
        st.caption("Closest past case suggests: " + plan["similar_case_action"])

    approve, reject, _ = st.columns([1, 1, 4])
    if approve.button("✅ Approve actions"):
        st.session_state.decisions.append((result["query"], "approved"))
        st.success("Actions approved and logged (demo: no real card is blocked).")
    if reject.button("✖ Reject"):
        st.session_state.decisions.append((result["query"], "rejected"))
        st.warning("Actions rejected; agent will handle manually.")

    with st.expander("Sources and retrieved context"):
        for source in result["sources"]:
            st.write("-", source)
        tab_policy, tab_tickets, tab_cases = st.tabs(["Policies", "Past tickets", "Cases"])
        with tab_policy:
            for p in result["context"]["policies"]:
                st.markdown(f"**{p['policy_title']} - Section {p['section']}** (score {p['score']})")
                st.text(p["text"][:600])
        with tab_tickets:
            for t in result["context"]["tickets"]:
                st.markdown(f"**{t['category']} | {t['risk_level']}** (score {t['score']})")
                st.write(t["query_text"])
                st.caption("Resolution: " + str(t["resolution_text"]))
        with tab_cases:
            for c in result["context"]["cases"]:
                st.markdown(f"**{c['id']} | {c['risk_level']}** (score {c['score']})")
                st.write(c["question"])
                st.caption("Action: " + c["suggested_action"])


def assistant_tab(settings: dict) -> None:
    """Main tab: query in, analysis out."""
    sample = st.selectbox("Try a sample query", SAMPLES)
    query = st.text_area("Customer query", value=sample, height=100,
                         placeholder="e.g. I see a transaction of ₹10,000 I didn't make")
    if st.button("Analyze", type="primary"):
        try:
            pipe = load_pipeline()
            with st.spinner("Analyzing..."):
                st.session_state.result = pipe.process_query(
                    query, settings["use_llm"], settings["transaction"], settings["top_k"])
            st.session_state.history.append(
                {"query": query[:50], "intent": st.session_state.result["nlp"]["intent"],
                 "risk": st.session_state.result["risk"]["risk_level"]})
        except ValueError as error:
            st.warning(str(error))
        except Exception as error:
            st.error(f"Something went wrong: {type(error).__name__}: {error}")
    if st.session_state.result:
        show_result(st.session_state.result)


def explorer_tab() -> None:
    """Paginated, filterable view of past tickets."""
    try:
        tickets = load_tickets()
    except FileNotFoundError:
        st.error("data/01_support_tickets.csv not found.")
        return
    col1, col2, col3 = st.columns(3)
    categories = col1.multiselect("Category", sorted(tickets["category"].unique()))
    risks = col2.multiselect("Risk level", ["High", "Medium", "Low"])
    search = col3.text_input("Search text")
    view = tickets
    if categories:
        view = view[view["category"].isin(categories)]
    if risks:
        view = view[view["risk_level"].isin(risks)]
    if search:
        view = view[view["query_text"].str.contains(search, case=False, na=False)]

    page_size = 10
    pages = max(1, -(-len(view) // page_size))
    page = st.number_input(f"Page (1-{pages})", 1, pages, 1)
    st.caption(f"{len(view)} tickets")
    columns = ["ticket_id", "category", "risk_level", "sentiment", "query_text", "resolution_text"]
    st.dataframe(view[columns].iloc[(page - 1) * page_size: page * page_size],
                 hide_index=True, use_container_width=True)


def main() -> None:
    """App entry point."""
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("decisions", [])
    st.session_state.setdefault("result", None)

    st.title("🏦 Banking Support & Fraud Intelligence")
    st.caption("NLP + RAG assistant for support agents. Suggestions only: an agent approves every action.")
    settings = sidebar_settings()
    if st.session_state.history:
        st.sidebar.subheader("Recent queries")
        st.sidebar.dataframe(pd.DataFrame(st.session_state.history[-5:]), hide_index=True)

    tab_assistant, tab_explorer = st.tabs(["Support assistant", "Ticket explorer"])
    with tab_assistant:
        assistant_tab(settings)
    with tab_explorer:
        explorer_tab()


main()
