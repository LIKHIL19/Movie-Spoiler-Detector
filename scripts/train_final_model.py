import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

from model import build_vectorizer, build_model, save_artifacts


TRAIN_FILE = "data/processed/train_unbalanced.csv"
VAL_FILE = "data/processed/val.csv"
TEST_FILE = "data/processed/test.csv"


def load_data(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path)


def evaluate(name, y_true, y_pred):
    print("\n" + "=" * 60)
    print(f"{name} EVALUATION")
    print("=" * 60)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=4))


def main():
    print("=" * 60)
    print("FINAL MODEL TRAINING")
    print("=" * 60)

    train_df = load_data(TRAIN_FILE)
    val_df = load_data(VAL_FILE)
    test_df = load_data(TEST_FILE)

    X_train = train_df["cleaned_review_text"]
    y_train = train_df["label"]

    X_val = val_df["cleaned_review_text"]
    y_val = val_df["label"]

    X_test = test_df["cleaned_review_text"]
    y_test = test_df["label"]

    print(f"\nTrain shape: {X_train.shape}")
    print(f"Val shape  : {X_val.shape}")
    print(f"Test shape : {X_test.shape}")

    # Build vectorizer
    vectorizer = build_vectorizer()

    print("\nFitting TF-IDF...")
    X_train_vec = vectorizer.fit_transform(X_train)

    # Transform val/test
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    # Build model
    model = build_model()

    print("\nTraining Logistic Regression...")
    model.fit(X_train_vec, y_train)

    # Validation evaluation
    print("\nEvaluating on validation set...")
    val_pred = model.predict(X_val_vec)
    evaluate("VALIDATION", y_val, val_pred)

    # Test evaluation
    print("\nEvaluating on test set...")
    test_pred = model.predict(X_test_vec)
    evaluate("TEST", y_test, test_pred)

    # Save model
    save_artifacts(vectorizer, model)


if __name__ == "__main__":
    main()