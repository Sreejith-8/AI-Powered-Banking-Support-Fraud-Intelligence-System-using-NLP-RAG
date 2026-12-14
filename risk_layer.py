"""Step 4 - Risk classification: rules + ML for text, ML for transactions."""
import os
import re

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
TEXT_MODEL_PATH = f'{BASE}/artifacts/risk_text_model.pkl'
TX_MODEL_PATH = f'{BASE}/artifacts/tx_risk_model.pkl'

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
RISK_CATEGORY = {"High": "Fraud", "Medium": "Sensitive", "Low": "General"}
HIGH_AMOUNT = 50_000       # Fraud Handling Policy, Section 5
MEDIUM_AMOUNT = 10_000

HIGH_SIGNALS = [
    "didn't make", "did not make", "didnt make", "not me", "unauthorized",
    "unauthorised", "stolen", "hacked", "phishing", "vishing", "sim swap",
    "otp", "cvv", "skimming", "someone used", "someone called", "claiming to be",
    "account takeover", "multiple transactions", "multiple small", "foreign",
    "international", "lost my card", "card is lost",
]
MEDIUM_SIGNALS = [
    "restricted", "freeze", "frozen", "rejected", "rejection", "lost my job",
    "emi", "moratorium", "mismatch", "don't match", "pending", "not credited",
    "complaint", "legal", "ombudsman", "dispute", "refund", "charged twice",
    "duplicate", "failed", "failing", "closure", "locked", "blocked",
]


def extract_amount(text: str) -> float:
    """Largest rupee amount mentioned in the text (0 if none)."""
    pattern = r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|k)?"
    amounts = []
    for number, unit in re.findall(pattern, text, flags=re.I):
        try:
            value = float(number.replace(",", ""))
        except ValueError:
            continue
        unit = unit.lower()
        if unit.startswith(("lakh", "lac")):
            value *= 100_000
        elif unit.startswith("crore"):
            value *= 10_000_000
        elif unit == "k":
            value *= 1_000
        amounts.append(value)
    return max(amounts, default=0.0)


def rule_risk(text: str, intent: str) -> tuple[str, list[str]]:
    """Policy-based risk level with the reasons that triggered it."""
    lowered = text.lower()
    amount = extract_amount(text)
    high_hits = [s for s in HIGH_SIGNALS if s in lowered]
    medium_hits = [s for s in MEDIUM_SIGNALS if s in lowered]
    reasons = []

    if amount > HIGH_AMOUNT:
        reasons.append(f"amount Rs {amount:,.0f} is above Rs {HIGH_AMOUNT:,}")
        return "High", reasons
    if intent == "Fraud" and high_hits:
        reasons.append("fraud incident signals: " + ", ".join(high_hits[:3]))
        return "High", reasons
    if high_hits and intent != "Fraud" and ("otp" in high_hits or "cvv" in high_hits):
        reasons.append("credential-sharing signals: " + ", ".join(high_hits[:3]))
        return "High", reasons
    if intent == "Fraud":
        reasons.append("fraud-related question without an active incident")
        return "Medium", reasons
    if amount >= MEDIUM_AMOUNT:
        reasons.append(f"amount Rs {amount:,.0f} is in the Rs 10,000-50,000 band")
        return "Medium", reasons
    if medium_hits:
        reasons.append("sensitive topic: " + ", ".join(medium_hits[:3]))
        return "Medium", reasons
    reasons.append("routine enquiry")
    return "Low", reasons


def build_text_risk_model() -> Pipeline:
    """TF-IDF + Logistic Regression predicting High / Medium / Low."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def load_risk_training_data() -> tuple[pd.Series, pd.Series]:
    """Texts and risk labels from tickets and QA pairs."""
    tickets = pd.read_csv(f'{BASE}/data/01_support_tickets.csv')
    qa = pd.read_json(f'{BASE}/data/04_qa_pairs.json')
    texts = pd.concat([tickets["query_text"], qa["question"]], ignore_index=True)
    labels = pd.concat([tickets["risk_level"], qa["risk_level"]], ignore_index=True)
    return texts, labels.astype(str).str.strip().str.title()


def train_text_risk_model() -> Pipeline:
    """Cross-validate, then train on all data and save the pickle."""
    texts, labels = load_risk_training_data()
    print(labels.value_counts(), "\n")
    folds = max(2, min(5, int(labels.value_counts().min())))
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    predicted = cross_val_predict(build_text_risk_model(), texts, labels, cv=cv)
    print(f"ML text risk ({folds}-fold CV):")
    print(classification_report(labels, predicted, zero_division=0))
    model = build_text_risk_model().fit(texts, labels)
    joblib.dump(model, TEXT_MODEL_PATH)
    print("Saved risk_text_model.pkl")
    return model


def predict_risk(text: str, intent: str | None = None) -> dict:
    """Hybrid risk: rules first, ML may only raise the level."""
    if intent is None:
        from nlp_layer import predict_intent
        intent = predict_intent(text)["intent"]

    level, reasons = rule_risk(text, intent)
    ml_level, ml_confidence = None, None
    if os.path.exists(TEXT_MODEL_PATH):
        model = joblib.load(TEXT_MODEL_PATH)
        probabilities = model.predict_proba([text])[0]
        best = probabilities.argmax()
        ml_level, ml_confidence = model.classes_[best], round(float(probabilities[best]), 3)
        if ml_confidence >= 0.6 and RISK_ORDER[ml_level] > RISK_ORDER[level]:
            level = ml_level
            reasons.append(f"ML model raised risk to {ml_level} ({ml_confidence:.0%})")

    return {"risk_level": level, "risk_category": RISK_CATEGORY[level],
            "reasons": reasons, "rule_ml_level": ml_level, "ml_confidence": ml_confidence,
            "amount_detected": extract_amount(text)}

# ------------------------------------------------------------ transaction model
TX_NUMERIC = ["amount_inr", "hour_of_day", "is_international", "velocity_flag",
              "geo_anomaly_flag", "high_amount_flag"]
TX_CATEGORICAL = ["transaction_type"]
TX_FLAGS = ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]


def load_transactions() -> pd.DataFrame:
    """Transactions with Yes/No flags converted to 1/0."""
    df = pd.read_csv(f'{BASE}/data/02_transactions.csv')
    for column in TX_FLAGS:
        df[column] = df[column].astype(str).str.strip().str.lower().isin(
            ["yes", "y", "true", "1"]).astype(int)
    return df


def build_tx_model(numeric: list[str]) -> Pipeline:
    """Random Forest on numeric features + one-hot transaction type."""
    prep = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), TX_CATEGORICAL),
    ])
    return Pipeline([("prep", prep),
                     ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                   random_state=42, n_jobs=-1))])


def train_tx_model() -> Pipeline:
    """Train with and without the flag columns, then save the full model."""
    df = load_transactions()
    train, test = train_test_split(df, test_size=0.25, stratify=df["fraud_label"],
                                   random_state=42)
    no_flags = ["amount_inr", "hour_of_day"]

    for name, numeric in [("WITHOUT flags (amount + hour + type only)", no_flags),
                          ("WITH flags (final model)", TX_NUMERIC)]:
        model = build_tx_model(numeric).fit(train[numeric + TX_CATEGORICAL], train["fraud_label"])
        features = test[numeric + TX_CATEGORICAL]
        probabilities = model.predict_proba(features)[:, 1]
        print(f"\n=== {name} ===")
        print(f"ROC-AUC: {roc_auc_score(test['fraud_label'], probabilities):.3f}")
        print(classification_report(test["fraud_label"], model.predict(features), zero_division=0))
        print(confusion_matrix(test["fraud_label"], model.predict(features)))

    joblib.dump(model, TX_MODEL_PATH)
    print("\nSaved tx_risk_model.pkl")
    return model


def score_transaction(transaction: dict) -> dict:
    """Fraud probability and risk level for one transaction (dict of its columns)."""
    model = joblib.load(TX_MODEL_PATH)
    row = pd.DataFrame([transaction])
    for column in TX_FLAGS:
        row[column] = row[column].astype(str).str.lower().isin(["yes", "y", "true", "1"]).astype(int)
    probability = float(model.predict_proba(row[TX_NUMERIC + TX_CATEGORICAL])[0, 1])
    level = "High" if probability >= 0.7 else "Medium" if probability >= 0.3 else "Low"
    return {"fraud_probability": round(probability, 3), "risk_level": level,
            "risk_category": RISK_CATEGORY[level]}


def combine_risk(text_risk: dict, tx_risk: dict | None = None) -> str:
    """Final level = the higher of the message risk and the transaction risk."""
    levels = [text_risk["risk_level"]] + ([tx_risk["risk_level"]] if tx_risk else [])
    return max(levels, key=lambda lv: RISK_ORDER[lv])
