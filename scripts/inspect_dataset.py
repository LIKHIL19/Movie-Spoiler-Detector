from pathlib import Path
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        # Try normal JSON first
        try:
            return pd.read_json(path)
        except ValueError:
            # If that fails, try JSON Lines
            return pd.read_json(path, lines=True)

    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)

    # Fallback attempts
    try:
        return pd.read_json(path)
    except Exception:
        pass

    try:
        return pd.read_json(path, lines=True)
    except Exception:
        pass

    raise ValueError("Unsupported or unreadable file format.")


def main():
    file_path = "data/raw/IMDB_reviews.json"   # change only if your filename is different

    print("=" * 60)
    print("LOADING DATASET")
    print("=" * 60)

    df = load_dataset(file_path)

    print("\nDataset loaded successfully.\n")

    print("=" * 60)
    print("BASIC INFO")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3))

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)
    print(df.isnull().sum())

    print("\n" + "=" * 60)
    print("DUPLICATES")
    print("=" * 60)
    print(f"Duplicate full rows: {df.duplicated().sum()}")

    if "review_text" in df.columns:
        review_text_duplicates = df["review_text"].duplicated().sum()
        print(f"Duplicate review_text rows: {review_text_duplicates}")
    else:
        print("Column 'review_text' not found.")

    print("\n" + "=" * 60)
    print("LABEL DISTRIBUTION")
    print("=" * 60)
    if "is_spoiler" in df.columns:
        print(df["is_spoiler"].value_counts(dropna=False))
    else:
        print("Column 'is_spoiler' not found.")

    print("\n" + "=" * 60)
    print("REVIEW LENGTH STATS")
    print("=" * 60)
    if "review_text" in df.columns:
        df["review_text"] = df["review_text"].astype(str)
        df["word_count"] = df["review_text"].apply(lambda x: len(x.split()))
        df["char_count"] = df["review_text"].apply(len)

        print("Word count stats:")
        print(df["word_count"].describe())

        print("\nCharacter count stats:")
        print(df["char_count"].describe())

        print("\nShortest review:")
        print(df.loc[df["word_count"].idxmin(), "review_text"][:300])

        print("\nLongest review preview:")
        print(df.loc[df["word_count"].idxmax(), "review_text"][:500])
    else:
        print("Column 'review_text' not found.")

    print("\n" + "=" * 60)
    print("LABEL CLEANING CHECK")
    print("=" * 60)
    if "is_spoiler" in df.columns:
        print("Unique label values:")
        print(df["is_spoiler"].astype(str).str.lower().unique())
    else:
        print("Column 'is_spoiler' not found.")

    print("\nPhase 1 inspection complete.")


if __name__ == "__main__":
    main()