
from pathlib import Path
import pandas as pd

from .data_loader import load_dataset, get_knockout_matches


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def preprocess_knockout_matches(df):
    knockout = get_knockout_matches(df)

    # Clean text columns
    text_columns = [
        "Round Number",
        "Location",
        "Home Team",
        "Away Team",
        "Result"
    ]

    for column in text_columns:
        knockout[column] = knockout[column].str.strip()

    # Create a consistent match ID
    knockout["Match ID"] = knockout["Match Number"].apply(
        lambda number: f"M{number}"
    )

    # Extract goals from the result
    goals = knockout["Result"].str.extract(
        r"(\d+)\s*-\s*(\d+)"
    )

    knockout["Home Goals"] = goals[0].astype(int)
    knockout["Away Goals"] = goals[1].astype(int)

    # Rename columns for easier use in the algorithm
    knockout = knockout.rename(columns={
        "Round Number": "Round",
        "Location": "Venue",
        "Home Team": "Home Team",
        "Away Team": "Away Team"
    })

    # Check that the extracted data is correct
    if len(knockout) != 15:
        raise ValueError("Expected exactly 15 knockout matches.")

    r16 = knockout[
        knockout["Round"] == "Round of 16"
    ]

    teams = set(r16["Home Team"]) | set(r16["Away Team"])

    if len(teams) != 16:
        raise ValueError(
            f"Expected 16 Round of 16 teams, found {len(teams)}."
        )

    return knockout, sorted(teams)


def save_processed_data(knockout, teams):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    knockout.to_csv(
        OUTPUT_DIR / "knockout_matches.csv",
        index=False
    )

    pd.DataFrame({"Team": teams}).to_csv(
        OUTPUT_DIR / "teams.csv",
        index=False
    )

    print("\nProcessed files saved successfully.")
    print("Knockout matches:", OUTPUT_DIR / "knockout_matches.csv")
    print("Teams:", OUTPUT_DIR / "teams.csv")


if __name__ == "__main__":
    dataset = load_dataset()

    knockout, teams = preprocess_knockout_matches(dataset)

    print("\n========== PREPROCESSED MATCHES ==========")
    print(knockout.to_string(index=False))

    print("\n========== ROUND OF 16 TEAMS ==========")
    for i, team in enumerate(teams, start=1):
        print(f"{i}. {team}")

    print("\nTotal teams:", len(teams))

    save_processed_data(knockout, teams)
