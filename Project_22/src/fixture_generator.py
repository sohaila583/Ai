
from pathlib import Path
import pandas as pd
from .data_loader import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "uefa-euro-2024-UTC.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

def get_qualified_teams(df):
    round_of_16 = df[
        df["Round Number"].astype(str).str.strip() == "Round of 16"
    ]

    teams = (
        set(round_of_16["Home Team"]) |
        set(round_of_16["Away Team"])
    )

    if len(teams) != 16:
        raise ValueError(
            f"Expected 16 qualified teams, found {len(teams)}."
        )

    return teams


def calculate_team_statistics(df, qualified_teams):
    group_matches = df[
        df["Round Number"].astype(str).str.strip().isin(
            ["1", "2", "3"]
        )
    ].copy()

    if group_matches.empty:
        raise ValueError(
            "No group-stage matches found. Check Round Number values."
        )

    scores = group_matches["Result"].astype(str).str.extract(
        r"^\s*(\d+)\s*-\s*(\d+)\s*$"
    )

    if scores.isnull().any().any():
        raise ValueError("Some group-stage results have an invalid format.")

    group_matches["Home Goals"] = scores[0].astype(int)
    group_matches["Away Goals"] = scores[1].astype(int)

    all_teams = (
        set(group_matches["Home Team"]) |
        set(group_matches["Away Team"])
    )

    stats = {
        team: {
            "Points": 0,
            "Wins": 0,
            "Goals Scored": 0,
            "Goals Conceded": 0
        }
        for team in all_teams
    }

    for _, match in group_matches.iterrows():
        home = match["Home Team"]
        away = match["Away Team"]

        hg = match["Home Goals"]
        ag = match["Away Goals"]

        stats[home]["Goals Scored"] += hg
        stats[home]["Goals Conceded"] += ag

        stats[away]["Goals Scored"] += ag
        stats[away]["Goals Conceded"] += hg

        if hg > ag:
            stats[home]["Points"] += 3
            stats[home]["Wins"] += 1

        elif ag > hg:
            stats[away]["Points"] += 3
            stats[away]["Wins"] += 1

        else:
            stats[home]["Points"] += 1
            stats[away]["Points"] += 1

    records = []

    for team in qualified_teams:
        values = stats[team]

        records.append({
            "Team": team,
            "Points": values["Points"],
            "Wins": values["Wins"],
            "Goals Scored": values["Goals Scored"],
            "Goals Conceded": values["Goals Conceded"],
            "Goal Difference": (
                values["Goals Scored"] -
                values["Goals Conceded"]
            )
        })

    ranking = pd.DataFrame(records)

    ranking = ranking.sort_values(
        by=[
            "Points",
            "Goal Difference",
            "Goals Scored",
            "Wins",
            "Team"
        ],
        ascending=[False, False, False, False, True]
    ).reset_index(drop=True)

    ranking["Seed"] = range(1, len(ranking) + 1)

    return ranking


def generate_fixtures(ranking):
    teams = ranking.set_index("Seed")["Team"].to_dict()

    pairings = [
        (1, 16),
        (8, 9),
        (5, 12),
        (4, 13),
        (6, 11),
        (3, 14),
        (7, 10),
        (2, 15)
    ]

    fixtures = []

    # Round of 16
    for i, (seed1, seed2) in enumerate(pairings, start=1):
        fixtures.append({
            "match_id": f"M{i}",
            "round": "Round of 16",
            "team1": teams[seed1],
            "team2": teams[seed2],
            "seed1": seed1,
            "seed2": seed2,
            "depends_on": []
        })

    # Quarter-finals
    for i in range(4):
        match1 = i * 2 + 1
        match2 = i * 2 + 2

        fixtures.append({
            "match_id": f"M{i + 9}",
            "round": "Quarter-final",
            "team1": f"Winner_M{match1}",
            "team2": f"Winner_M{match2}",
            "seed1": None,
            "seed2": None,
            "depends_on": [f"M{match1}", f"M{match2}"]
        })

    # Semi-finals
    for i in range(2):
        match1 = i * 2 + 9
        match2 = i * 2 + 10

        fixtures.append({
            "match_id": f"M{i + 13}",
            "round": "Semi-final",
            "team1": f"Winner_M{match1}",
            "team2": f"Winner_M{match2}",
            "seed1": None,
            "seed2": None,
            "depends_on": [f"M{match1}", f"M{match2}"]
        })

    # Final
    fixtures.append({
        "match_id": "M15",
        "round": "Final",
        "team1": "Winner_M13",
        "team2": "Winner_M14",
        "seed1": None,
        "seed2": None,
        "depends_on": ["M13", "M14"]
    })

    return fixtures


def save_outputs(ranking, fixtures):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking_path = OUTPUT_DIR / "seed_ranking.csv"
    fixtures_path = OUTPUT_DIR / "fixtures.csv"

    ranking.to_csv(ranking_path, index=False)

    fixtures_df = pd.DataFrame(fixtures)

    fixtures_df["depends_on"] = fixtures_df["depends_on"].apply(
        lambda dependencies: ",".join(dependencies)
    )

    fixtures_df.to_csv(fixtures_path, index=False)

    print("\n========== FILES SAVED ==========")
    print(f"Seed ranking: {ranking_path}")
    print(f"Fixtures: {fixtures_path}")


if __name__ == "__main__":
    dataset = load_dataset()

    qualified_teams = get_qualified_teams(dataset)

    ranking = calculate_team_statistics(
        dataset,
        qualified_teams
    )

    fixtures = generate_fixtures(ranking)

    print("\n========== TEAM SEEDING ==========")
    print(ranking.to_string(index=False))

    print("\n========== SEEDED ROUND OF 16 ==========")

    for fixture in fixtures[:8]:
        print(
            f'{fixture["match_id"]}: '
            f'{fixture["team1"]} vs {fixture["team2"]}'
        )

    print("\nTotal qualified teams:", len(ranking))
    print("Total tournament matches:", len(fixtures))

    save_outputs(ranking, fixtures)
