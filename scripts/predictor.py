import html
import json
import re
from pathlib import Path

import joblib
import numpy as np


DEFAULT_MODEL_DIR = "models"
DEFAULT_THRESHOLD = 0.50


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_noise(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = re.sub(r"[^a-z0-9\s.,!?']", " ", text)
    text = re.sub(r"[.]{2,}", ".", text)
    text = re.sub(r"[!]{2,}", "!", text)
    text = re.sub(r"[?]{2,}", "?", text)
    text = re.sub(r"[,]{2,}", ",", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text(text: str) -> str:
    text = normalize_text(text)
    text = remove_noise(text)
    return text


def word_count(text: str) -> int:
    if not isinstance(text, str):
        return 0
    return len(text.split())


def validate_input(text: str, min_words: int = 5):
    if text is None:
        return False, "Input is empty."

    if not isinstance(text, str):
        return False, "Input must be a string."

    raw = text.strip()
    if raw == "":
        return False, "Input is empty."

    cleaned = clean_text(raw)
    if cleaned == "":
        return False, "Input becomes empty after cleaning."

    if word_count(cleaned) < min_words:
        return False, f"Please enter at least {min_words} meaningful words."

    return True, ""


def load_metadata(model_dir=DEFAULT_MODEL_DIR):
    metadata_path = Path(model_dir) / "model_metadata.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def load_artifacts(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)

    vectorizer_path = model_dir / "tfidf_vectorizer.pkl"
    model_path = model_dir / "spoiler_model.pkl"

    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)
    metadata = load_metadata(model_dir)

    threshold = metadata.get("threshold", DEFAULT_THRESHOLD)

    return vectorizer, model, threshold, metadata


def get_risk_level(spoiler_probability: float) -> str:
    if spoiler_probability < 0.40:
        return "Safe"
    elif spoiler_probability < 0.70:
        return "Possibly Spoiler"
    return "High Spoiler Risk"


def get_message(predicted_class: int, risk_level: str) -> str:
    if predicted_class == 1:
        if risk_level == "High Spoiler Risk":
            return "This review is highly likely to contain spoilers."
        return "This review is likely to contain spoilers."
    return "This review is likely safe and does not strongly indicate spoilers."


def get_feature_contributions(vectorizer, model, cleaned_text: str, top_k: int = 8):
    """
    Returns top positive contribution terms toward spoiler class.
    Contribution = tfidf_value * coefficient
    """
    X = vectorizer.transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]

    row = X.tocoo()
    contributions = []

    for col_idx, tfidf_value in zip(row.col, row.data):
        contribution = float(tfidf_value * coefs[col_idx])
        if contribution > 0:
            contributions.append({
                "term": feature_names[col_idx],
                "tfidf": float(tfidf_value),
                "coef": float(coefs[col_idx]),
                "contribution": contribution,
            })

    contributions.sort(key=lambda x: x["contribution"], reverse=True)

    # remove duplicates by term just in case
    seen = set()
    top_terms = []
    for item in contributions:
        term = item["term"]
        if term not in seen:
            top_terms.append(item)
            seen.add(term)
        if len(top_terms) >= top_k:
            break

    return top_terms


def build_highlighted_html(original_text: str, top_terms):
    """
    Highlights top contributing words/phrases in original text.
    Longer phrases are highlighted first to avoid partial overlap.
    """
    escaped_text = html.escape(original_text)

    if not top_terms:
        return escaped_text.replace("\n", "<br>")

    # sort longer phrases first
    sorted_terms = sorted(
        [t["term"] for t in top_terms],
        key=lambda x: len(x),
        reverse=True
    )

    # temporary placeholders to avoid nested replacement collisions
    placeholders = {}

    for i, term in enumerate(sorted_terms):
        placeholder = f"__HL_{i}__"
        safe_term = html.escape(term)

        pattern = re.compile(rf"(?i)\b{re.escape(safe_term)}\b")

        def repl(match):
            matched_text = match.group(0)
            highlighted = (
                f'<span style="background: linear-gradient(90deg, #ffb347, #ff7043); '
                f'color: #111; padding: 2px 6px; border-radius: 8px; font-weight: 700;">'
                f'{matched_text}</span>'
            )
            placeholders[placeholder + matched_text] = highlighted
            return placeholder + matched_text

        escaped_text = pattern.sub(repl, escaped_text)

    for key, value in placeholders.items():
        escaped_text = escaped_text.replace(key, value)

    return escaped_text.replace("\n", "<br>")


def predict_review(text: str, model_dir=DEFAULT_MODEL_DIR, top_k_terms: int = 8):
    is_valid, error_message = validate_input(text)
    if not is_valid:
        return {
            "success": False,
            "error": error_message,
            "input_text": text,
        }

    cleaned = clean_text(text)

    vectorizer, model, threshold, metadata = load_artifacts(model_dir)

    X = vectorizer.transform([cleaned])

    probabilities = model.predict_proba(X)[0]
    safe_probability = float(probabilities[0])
    spoiler_probability = float(probabilities[1])

    predicted_class = int(spoiler_probability >= threshold)
    predicted_label = "Spoiler" if predicted_class == 1 else "Non-Spoiler"
    confidence = spoiler_probability if predicted_class == 1 else safe_probability

    risk_level = get_risk_level(spoiler_probability)
    message = get_message(predicted_class, risk_level)

    top_terms = get_feature_contributions(
        vectorizer=vectorizer,
        model=model,
        cleaned_text=cleaned,
        top_k=top_k_terms,
    )

    highlighted_review_html = build_highlighted_html(text, top_terms)

    result = {
        "success": True,
        "input_text": text,
        "cleaned_text": cleaned,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "spoiler_probability": round(spoiler_probability, 4),
        "safe_probability": round(safe_probability, 4),
        "confidence": round(confidence, 4),
        "threshold_used": threshold,
        "risk_level": risk_level,
        "message": message,
        "model_dir": str(model_dir),
        "metadata_found": bool(metadata),
        "top_spoiler_terms": top_terms,
        "highlighted_review_html": highlighted_review_html,
    }

    return result


def pretty_print_result(result: dict):
    print("\n" + "=" * 60)
    print("INFERENCE RESULT")
    print("=" * 60)

    if not result.get("success", False):
        print(f"Error: {result.get('error', 'Unknown error')}")
        return

    print(f"Prediction          : {result['predicted_label']}")
    print(f"Predicted Class     : {result['predicted_class']}")
    print(f"Confidence          : {result['confidence']:.4f}")
    print(f"Spoiler Probability : {result['spoiler_probability']:.4f}")
    print(f"Safe Probability    : {result['safe_probability']:.4f}")
    print(f"Threshold Used      : {result['threshold_used']:.2f}")
    print(f"Risk Level          : {result['risk_level']}")
    print(f"Message             : {result['message']}")

    print("\nTop Spoiler Terms:")
    for item in result.get("top_spoiler_terms", []):
        print(f"- {item['term']} ({item['contribution']:.4f})")

    print("\nCleaned Text Preview:")
    print(result["cleaned_text"][:400])