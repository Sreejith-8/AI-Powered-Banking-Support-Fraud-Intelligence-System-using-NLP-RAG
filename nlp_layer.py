"""Step 1 - NLP layer: intent classification and sentiment/urgency detection."""
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
INTENT_MODEL_PATH = f'{BASE}/artifacts/intent_model.pkl'
SENTIMENT_MODEL_PATH = f'{BASE}/artifacts/sentiment_model.pkl'

_vader = SentimentIntensityAnalyzer()

URGENCY_KEYWORDS = [
    "immediately", "urgent", "asap", "right now", "emergency", "stolen",
    "unauthorized", "unauthorised", "didn't make", "did not make", "not me",
    "fraud", "scam", "hacked", "blocked", "locked", "otp", "cvv", "stuck",
    "still not", "again and again", "worst", "no response", "angry",
]


def to_intent(category) -> str:
    """Map a raw category to Fraud / Loan / KYC / General."""
    text = str(category).strip().lower()
    if text.startswith("fraud"):
        return "Fraud"
    if text.startswith("loan"):
        return "Loan"
    if text.startswith("kyc"):
        return "KYC"
    return "General"


def build_text_model() -> Pipeline:
    """TF-IDF (1-2 word n-grams) + Logistic Regression."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def load_training_data():
    """Read tickets and QA pairs straight from the data folder."""
    tickets = pd.read_csv(f'{BASE}/data/01_support_tickets.csv')
    qa_pairs = pd.read_json(f'{BASE}/data/04_qa_pairs.json')
    tickets["intent"] = tickets["category"].apply(to_intent)
    qa_pairs["intent"] = qa_pairs["category"].apply(to_intent)
    return tickets, qa_pairs


def analyze_sentiment_rules(text: str) -> dict:
    """VADER + keyword rules -> urgency level and frustration flag."""
    compound = _vader.polarity_scores(text)["compound"]
    lowered = text.lower()
    keyword_hits = sum(1 for word in URGENCY_KEYWORDS if word in lowered)
    shouting = len(re.findall(r"\b[A-Z]{4,}\b", text))
    score = (keyword_hits * 2 + text.count("!") + shouting
             + (2 if compound <= -0.5 else 1 if compound <= -0.2 else 0))
    urgency = "High" if score >= 5 else "Medium" if score >= 2 else "Low"
    return {"vader_score": round(compound, 3), "urgency_score": score,
            "urgency": urgency, "frustrated": compound <= -0.3 or urgency == "High"}


def predict_intent(text: str, model=None) -> dict:
    """Return the predicted intent with its confidence."""
    model = model or joblib.load(INTENT_MODEL_PATH)
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    return {"intent": model.classes_[best],
            "confidence": round(float(probabilities[best]), 3)}


def analyze_query(text: str, intent_model=None, sentiment_model=None) -> dict:
    """Full NLP layer output for one customer message."""
    result = predict_intent(text, intent_model)
    result.update(analyze_sentiment_rules(text))
    if sentiment_model is None and os.path.exists(SENTIMENT_MODEL_PATH):
        sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    if sentiment_model is not None:
        result["emotion"] = sentiment_model.predict([text])[0]
    return result


import os  # placed last so it is available to analyze_query
