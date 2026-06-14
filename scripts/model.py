import json
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def build_vectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
    )


def build_model(
    C=1.0,
    solver="liblinear",
    class_weight="balanced",
    max_iter=2000,
    random_state=42,
):
    return LogisticRegression(
        C=C,
        solver=solver,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
    )


def save_artifacts(vectorizer, model, metadata=None, output_dir="models"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, output_path / "tfidf_vectorizer.pkl")
    joblib.dump(model, output_path / "spoiler_model.pkl")

    if metadata is not None:
        with open(output_path / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

    print(f"\nSaved artifacts to: {output_path}")