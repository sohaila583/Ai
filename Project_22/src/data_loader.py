
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "uefa-euro-2024-UTC.csv"
)


def load_dataset():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    return df


def inspect_dataset(df):
    print("\n========== DATASET INFORMATION ==========")

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 5 matches:")
    print(df.head())


def get_knockout_matches(df):
    knockout_rounds = [
        "Round of 16",
        "Quarter Finals",
        "Semi Finals",
        "Final"
    ]

    knockout = df[
        df["Round Number"].isin(knockout_rounds)
    ].copy()

    knockout["Date"] = pd.to_datetime(
        knockout["Date"],
        format="%d/%m/%Y %H:%M"
    )

    return knockout.sort_values(
        ["Date", "Match Number"]
    ).reset_index(drop=True)


if __name__ == "__main__":
    dataset = load_dataset()

    inspect_dataset(dataset)

    knockout = get_knockout_matches(dataset)

    print("\n========== KNOCKOUT MATCHES ==========")
    print(knockout.to_string(index=False))

    print("\nNumber of knockout matches:", len(knockout))
