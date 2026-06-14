from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_FILE = "data/processed/reviews_clean.csv"
OUTPUT_DIR = "data/processed"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  


def print_distribution(name: str, df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().sort_index()
    total = len(df)

    print(f"\n{name} shape: {df.shape}")
    print("Label distribution:")
    for label, count in counts.items():
        pct = (count / total) * 100
        print(f"  label={label}: {count} ({pct:.2f}%)")


def undersample_majority(train_df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    minority_df = train_df[train_df["label"] == 1].copy()
    majority_df = train_df[train_df["label"] == 0].copy()

    minority_count = len(minority_df)
    majority_count = len(majority_df)

    if minority_count == 0 or majority_count == 0:
        raise ValueError("Training set must contain both classes.")

    # Randomly sample majority class down to minority size
    majority_downsampled = majority_df.sample(
        n=minority_count,
        random_state=random_state
    )

    balanced_df = pd.concat([minority_df, majority_downsampled], axis=0)
    balanced_df = balanced_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    return balanced_df


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(input_path)

    required_cols = {"review_text", "cleaned_review_text", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print("=" * 60)
    print("LOADING CLEAN DATASET")
    print("=" * 60)
    print(f"Loaded shape: {df.shape}")
    print_distribution("FULL DATASET", df)

    # First split: train vs temp (val+test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(TEST_SIZE + VAL_SIZE),
        stratify=df["label"],
        random_state=RANDOM_STATE
    )

    # Second split: temp into val and test equally
    # Since temp is 20% and we want val=10%, test=10%, use 50/50 split
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE
    )

    print("\n" + "=" * 60)
    print("AFTER TRAIN / VAL / TEST SPLIT")
    print("=" * 60)
    print_distribution("TRAIN (UNBALANCED)", train_df)
    print_distribution("VALIDATION", val_df)
    print_distribution("TEST", test_df)

    # Balance only the training set
    train_balanced_df = undersample_majority(train_df, random_state=RANDOM_STATE)

    print("\n" + "=" * 60)
    print("BALANCED TRAINING SET")
    print("=" * 60)
    print_distribution("TRAIN (BALANCED)", train_balanced_df)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train_unbalanced.csv", index=False)
    train_balanced_df.to_csv(output_dir / "train_balanced.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print("\nSaved files:")
    print(f"  {output_dir / 'train_unbalanced.csv'}")
    print(f"  {output_dir / 'train_balanced.csv'}")
    print(f"  {output_dir / 'val.csv'}")
    print(f"  {output_dir / 'test.csv'}")


if __name__ == "__main__":
    main()