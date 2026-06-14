import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from model import build_vectorizer, build_model, save_artifacts


TRAIN_FILE = "data/processed/train_unbalanced.csv"
VAL_FILE = "data/processed/val.csv"
TEST_FILE = "data/processed/test.csv"
OUTPUT_DIR = "models_tuned"

RANDOM_STATE = 42


def load_data(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path)


def apply_threshold(probabilities, threshold):
    return (probabilities >= threshold).astype(int)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def print_metrics_block(title, metrics):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1       : {metrics['f1']:.4f}")


def evaluate_full(name, y_true, y_pred):
    print("\n" + "=" * 60)
    print(f"{name} EVALUATION")
    print("=" * 60)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4))


def better_candidate(new_metrics, best_metrics):
    """
    Ranking priority:
    1. Higher F1
    2. Higher Recall
    3. Higher Precision
    4. Higher Accuracy
    """
    if best_metrics is None:
        return True

    keys = ["f1", "recall", "precision", "accuracy"]
    for key in keys:
        if new_metrics[key] > best_metrics[key]:
            return True
        if new_metrics[key] < best_metrics[key]:
            return False

    return False


def main():
    print("=" * 60)
    print("TUNED FINAL MODEL TRAINING")
    print("=" * 60)

    train_df = load_data(TRAIN_FILE)
    val_df = load_data(VAL_FILE)
    test_df = load_data(TEST_FILE)

    required_cols = {"cleaned_review_text", "label"}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{name} file missing required columns: {missing}")

    X_train = train_df["cleaned_review_text"].astype(str)
    y_train = train_df["label"].astype(int)

    X_val = val_df["cleaned_review_text"].astype(str)
    y_val = val_df["label"].astype(int)

    X_test = test_df["cleaned_review_text"].astype(str)
    y_test = test_df["label"].astype(int)

    print(f"\nTrain shape: {X_train.shape}")
    print(f"Val shape  : {X_val.shape}")
    print(f"Test shape : {X_test.shape}")

    print("\nTrain label distribution:")
    print(y_train.value_counts())

    # Small but meaningful search space
    vectorizer_grid = {
        "max_features": [10000, 20000],
        "ngram_range": [(1, 1), (1, 2)],
        "min_df": [2, 5],
        "max_df": [0.95],
        "sublinear_tf": [True],
    }

    model_grid = {
        "C": [0.5, 1.0, 2.0],
        "solver": ["liblinear"],
        "class_weight": ["balanced"],
    }

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60]

    vectorizer_param_list = list(itertools.product(
        vectorizer_grid["max_features"],
        vectorizer_grid["ngram_range"],
        vectorizer_grid["min_df"],
        vectorizer_grid["max_df"],
        vectorizer_grid["sublinear_tf"],
    ))

    model_param_list = list(itertools.product(
        model_grid["C"],
        model_grid["solver"],
        model_grid["class_weight"],
    ))

    total_experiments = len(vectorizer_param_list) * len(model_param_list)
    print(f"\nTotal model configurations to try: {total_experiments}")
    print(f"Thresholds per configuration       : {len(thresholds)}")

    best_result = None
    all_results = []

    experiment_num = 0
    overall_start = time.time()

    for vec_params in vectorizer_param_list:
        max_features, ngram_range, min_df, max_df, sublinear_tf = vec_params

        vectorizer = build_vectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
        )

        print("\n" + "-" * 60)
        print(
            f"Vectorizer => max_features={max_features}, "
            f"ngram_range={ngram_range}, min_df={min_df}, "
            f"max_df={max_df}, sublinear_tf={sublinear_tf}"
        )
        print("Fitting TF-IDF on training data...")
        X_train_vec = vectorizer.fit_transform(X_train)
        X_val_vec = vectorizer.transform(X_val)

        for model_params in model_param_list:
            experiment_num += 1
            C, solver, class_weight = model_params

            print("\n" + "=" * 60)
            print(f"Experiment {experiment_num}/{total_experiments}")
            print(
                f"Model => C={C}, solver={solver}, class_weight={class_weight}"
            )
            print("=" * 60)

            model = build_model(
                C=C,
                solver=solver,
                class_weight=class_weight,
                max_iter=2000,
                random_state=RANDOM_STATE,
            )

            start = time.time()
            model.fit(X_train_vec, y_train)
            train_time = time.time() - start

            val_probs = model.predict_proba(X_val_vec)[:, 1]

            best_threshold_for_this_model = None
            best_metrics_for_this_model = None

            for threshold in thresholds:
                val_pred = apply_threshold(val_probs, threshold)
                metrics = compute_metrics(y_val, val_pred)

                row = {
                    "max_features": max_features,
                    "ngram_range": str(ngram_range),
                    "min_df": min_df,
                    "max_df": max_df,
                    "sublinear_tf": sublinear_tf,
                    "C": C,
                    "solver": solver,
                    "class_weight": class_weight,
                    "threshold": threshold,
                    "val_accuracy": metrics["accuracy"],
                    "val_precision": metrics["precision"],
                    "val_recall": metrics["recall"],
                    "val_f1": metrics["f1"],
                    "train_time_seconds": train_time,
                }
                all_results.append(row)

                if better_candidate(metrics, best_metrics_for_this_model):
                    best_metrics_for_this_model = metrics
                    best_threshold_for_this_model = threshold

            print(f"Best threshold for this config: {best_threshold_for_this_model}")
            print_metrics_block("BEST VALIDATION METRICS FOR THIS CONFIG", best_metrics_for_this_model)

            candidate_result = {
                "vectorizer_params": {
                    "max_features": max_features,
                    "ngram_range": ngram_range,
                    "min_df": min_df,
                    "max_df": max_df,
                    "sublinear_tf": sublinear_tf,
                },
                "model_params": {
                    "C": C,
                    "solver": solver,
                    "class_weight": class_weight,
                },
                "threshold": best_threshold_for_this_model,
                "val_metrics": best_metrics_for_this_model,
            }

            if best_result is None or better_candidate(
                candidate_result["val_metrics"], best_result["val_metrics"]
            ):
                best_result = candidate_result

    overall_time = time.time() - overall_start

    print("\n" + "#" * 60)
    print("BEST OVERALL CONFIGURATION")
    print("#" * 60)
    print(json.dumps({
        "vectorizer_params": {
            **best_result["vectorizer_params"],
            "ngram_range": list(best_result["vectorizer_params"]["ngram_range"]),
        },
        "model_params": best_result["model_params"],
        "threshold": best_result["threshold"],
        "val_metrics": best_result["val_metrics"],
    }, indent=4))

    # Refit best model once more cleanly
    best_vectorizer = build_vectorizer(**best_result["vectorizer_params"])
    X_train_vec = best_vectorizer.fit_transform(X_train)
    X_val_vec = best_vectorizer.transform(X_val)
    X_test_vec = best_vectorizer.transform(X_test)

    best_model = build_model(**best_result["model_params"])
    print("\nTraining best model on training split...")
    best_model.fit(X_train_vec, y_train)

    best_threshold = best_result["threshold"]

    # Validation evaluation with tuned threshold
    val_probs = best_model.predict_proba(X_val_vec)[:, 1]
    val_pred = apply_threshold(val_probs, best_threshold)
    val_metrics = compute_metrics(y_val, val_pred)

    print_metrics_block("FINAL VALIDATION METRICS (TUNED)", val_metrics)
    evaluate_full("VALIDATION", y_val, val_pred)

    # Test evaluation with same threshold chosen on validation
    test_probs = best_model.predict_proba(X_test_vec)[:, 1]
    test_pred = apply_threshold(test_probs, best_threshold)
    test_metrics = compute_metrics(y_test, test_pred)

    print_metrics_block("FINAL TEST METRICS (TUNED)", test_metrics)
    evaluate_full("TEST", y_test, test_pred)

    # Save artifacts + metadata
    metadata = {
        "vectorizer_params": {
            **best_result["vectorizer_params"],
            "ngram_range": list(best_result["vectorizer_params"]["ngram_range"]),
        },
        "model_params": best_result["model_params"],
        "threshold": best_threshold,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "search_space": {
            "vectorizer_grid": {
                "max_features": vectorizer_grid["max_features"],
                "ngram_range": [list(x) for x in vectorizer_grid["ngram_range"]],
                "min_df": vectorizer_grid["min_df"],
                "max_df": vectorizer_grid["max_df"],
                "sublinear_tf": vectorizer_grid["sublinear_tf"],
            },
            "model_grid": model_grid,
            "thresholds": thresholds,
        },
        "total_experiments": total_experiments,
        "overall_time_seconds": overall_time,
    }

    results_df = pd.DataFrame(all_results).sort_values(
        by=["val_f1", "val_recall", "val_precision", "val_accuracy"],
        ascending=False,
    )
    results_path = Path(OUTPUT_DIR)
    results_path.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path / "tuning_results.csv", index=False)

    save_artifacts(
        vectorizer=best_vectorizer,
        model=best_model,
        metadata=metadata,
        output_dir=OUTPUT_DIR,
    )

    print(f"\nSaved tuning table to: {results_path / 'tuning_results.csv'}")
    print("\nDone.")


if __name__ == "__main__":
    main()