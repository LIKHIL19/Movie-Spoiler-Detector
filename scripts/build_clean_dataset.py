from pathlib import Path
import pandas as pd

from preprocess import clean_text, word_count


RAW_FILE = "data/raw/IMDB_reviews.json"
OUTPUT_FILE = "data/processed/reviews_clean.csv"


def load_dataset(file_path: str) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)

    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)

    try:
        return pd.read_csv(path)
    except Exception:
        pass

    try:
        return pd.read_json(path)
    except Exception:
        pass

    try:
        return pd.read_json(path, lines=True)
    except Exception:
        pass

    raise ValueError("Unsupported or unreadable file format.")


def normalize_label(value):
    value = str(value).strip().lower()
    if value == "true":
        return 1
    if value == "false":
        return 0
    raise ValueError(f"Unexpected label value: {value}")


def main():
    print("=" * 60)
    print("BUILDING CLEAN DATASET")
    print("=" * 60)

    df = load_dataset(RAW_FILE)

    print(f"\nLoaded shape: {df.shape}")

    # Keep only required columns
    df = df[["review_text", "is_spoiler"]].copy()
    print(f"After selecting needed columns: {df.shape}")

    # Rename label column
    df = df.rename(columns={"is_spoiler": "label"})

    # Normalize labels
    df["label"] = df["label"].apply(normalize_label)

    # Remove exact duplicate texts
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["review_text"]).copy()
    after_dupes = len(df)
    print(f"Removed duplicate review_text rows: {before_dupes - after_dupes}")

    # Basic text cleanup
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df["cleaned_review_text"] = df["review_text"].apply(clean_text)

    # Remove blank / junk rows
    df["clean_word_count"] = df["cleaned_review_text"].apply(word_count)

    before_short = len(df)
    df = df[df["cleaned_review_text"] != ""].copy()
    df = df[df["clean_word_count"] >= 5].copy()
    after_short = len(df)
    print(f"Removed blank/very short rows: {before_short - after_short}")

    # Final column order
    df = df[["review_text", "cleaned_review_text", "label"]].copy()

    print(f"\nFinal cleaned shape: {df.shape}")
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\nSaved cleaned dataset to: {OUTPUT_FILE}")
    print("\nFirst 3 cleaned rows:")
    print(df.head(3))


if __name__ == "__main__":
    main()