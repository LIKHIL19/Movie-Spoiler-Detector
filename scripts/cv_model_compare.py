from pathlib import Path
import time
import warnings

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore")

INPUT_FILE = "data/processed/dev_subset_100k.csv"
RESULTS_FILE = "data/processed/cv_results_100k.csv"
RANDOM_STATE = 42
N_SPLITS = 5


def get_models():
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
    }

    # Optional XGBoost
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except ImportError:
        print("XGBoost not installed. Skipping XGBoost.\n"
              "Install with: pip install xgboost")

    return models


def build_pipeline(model):
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        ("model", model),
    ])


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            f"Run create_dev_subset.py first."
        )

    df = pd.read_csv(input_path)

    required_cols = {"cleaned_review_text", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df["cleaned_review_text"].astype(str)
    y = df["label"].astype(int)

    print("=" * 60)
    print("CROSS-VALIDATION MODEL COMPARISON ON 100K CLEANED SUBSET")
    print("=" * 60)
    print(f"Dataset shape: {df.shape}")
    print("\nLabel distribution:")
    print(y.value_counts())

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    models = get_models()
    results = []

    for model_name, model in models.items():
        print("\n" + "=" * 60)
        print(f"Running CV for: {model_name}")
        print("=" * 60)

        pipeline = build_pipeline(model)

        start_time = time.time()

        cv_scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        )

        elapsed = time.time() - start_time

        row = {
            "model": model_name,
            "cv_folds": N_SPLITS,
            "mean_accuracy": cv_scores["test_accuracy"].mean(),
            "std_accuracy": cv_scores["test_accuracy"].std(),
            "mean_precision": cv_scores["test_precision"].mean(),
            "std_precision": cv_scores["test_precision"].std(),
            "mean_recall": cv_scores["test_recall"].mean(),
            "std_recall": cv_scores["test_recall"].std(),
            "mean_f1": cv_scores["test_f1"].mean(),
            "std_f1": cv_scores["test_f1"].std(),
            "time_seconds": elapsed,
        }
        results.append(row)

        print(f"Accuracy : {row['mean_accuracy']:.4f} ± {row['std_accuracy']:.4f}")
        print(f"Precision: {row['mean_precision']:.4f} ± {row['std_precision']:.4f}")
        print(f"Recall   : {row['mean_recall']:.4f} ± {row['std_recall']:.4f}")
        print(f"F1       : {row['mean_f1']:.4f} ± {row['std_f1']:.4f}")
        print(f"Time (s) : {row['time_seconds']:.2f}")

    results_df = pd.DataFrame(results).sort_values(
        by=["mean_f1", "mean_recall", "mean_precision"],
        ascending=False
    ).reset_index(drop=True)

    output_path = Path(RESULTS_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL RANKING")
    print("=" * 60)
    print(results_df)

    print(f"\nSaved CV results to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()