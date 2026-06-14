from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = "data/processed/reviews_clean.csv"
OUTPUT_FILE = "data/processed/dev_subset_100k.csv"
SUBSET_SIZE = 100000
RANDOM_STATE = 42


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(input_path)

    required_cols = {"review_text", "cleaned_review_text", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if SUBSET_SIZE >= len(df):
        raise ValueError(
            f"SUBSET_SIZE={SUBSET_SIZE} must be smaller than dataset size={len(df)}"
        )

    print("=" * 60)
    print("CREATING STRATIFIED 100K DEVELOPMENT SUBSET")
    print("=" * 60)
    print(f"Full cleaned dataset shape: {df.shape}")
    print("\nFull dataset label distribution:")
    print(df["label"].value_counts(normalize=False))
    print(df["label"].value_counts(normalize=True).round(4))

    # Stratified sampling by splitting off exactly 100k rows
    _, subset_df = train_test_split(
        df,
        test_size=SUBSET_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    subset_df = subset_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    print("\nSubset shape:")
    print(subset_df.shape)

    print("\nSubset label distribution:")
    print(subset_df["label"].value_counts(normalize=False))
    print(subset_df["label"].value_counts(normalize=True).round(4))

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset_df.to_csv(output_path, index=False)

    print(f"\nSaved subset to: {OUTPUT_FILE}")
    print("\nFirst 3 rows:")
    print(subset_df.head(3))


if __name__ == "__main__":
    main()