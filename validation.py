from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
import pandas as pd
from .problem_config import (FIXTURES_PATH, VENUES, TIME_SLOTS, MINIMUM_REST_DAYS, MATCH_DURATION_HOURS)
from .schedule import (TOURNAMENT_START_DATE, NUMBER_OF_DAYS)


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"

BASELINE_PATH = RESULTS_DIR / "baseline_schedule.csv"


# ==========================================
# 2. DATA LOADING
# ==========================================

def load_schedule():

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            "baseline_schedule.csv not found. Run baseline.py first."
        )

    return pd.read_csv(BASELINE_PATH)


def load_fixtures():

    if not FIXTURES_PATH.exists():
        raise FileNotFoundError(
            "fixtures.csv not found. Run fixture_generator.py first."
        )

    return pd.read_csv(FIXTURES_PATH)


# ==========================================
# 3. VALIDATION
# ==========================================

def make_error(error_type, message):

    return {"type": error_type, "message": message}


def validate_schedule(schedule=None, fixtures=None, verbose=True):

    if schedule is None:
        schedule = load_schedule()

    if fixtures is None:
        fixtures = load_fixtures()

    # Check required fixture columns

    required_fixture_columns = [
        "match_id",
        "team1",
        "team2",
        "depends_on"
    ]

    for column in required_fixture_columns:

        if column not in fixtures.columns:
            raise ValueError(
                f"Missing required fixture column: {column}"
            )

    schedule = schedule.copy()

    errors = []

    required_columns = [
        "match_id",
        "date",
        "time",
        "venue"
    ]

    # Check required schedule columns

    for column in required_columns:

        if column not in schedule.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # --------------------------------------
    # 1. Match completeness
    # --------------------------------------

    expected_matches = set(
        fixtures["match_id"].astype(str)
    )

    actual_matches = set(
        schedule["match_id"].astype(str)
    )

    missing_matches = expected_matches - actual_matches

    unexpected_matches = actual_matches - expected_matches

    for match_id in sorted(missing_matches):
        errors.append(
            make_error("missing_match", f"Missing match: {match_id}")
        )

    for match_id in sorted(unexpected_matches):
        errors.append(
            make_error("unexpected_match", f"Unexpected match: {match_id}")
        )

    if schedule["match_id"].duplicated().any():

        duplicates = schedule.loc[
            schedule["match_id"].duplicated(keep=False),
            "match_id"
        ].astype(str).unique().tolist()

        for match_id in duplicates:
            errors.append(
                make_error("duplicate_match", f"Duplicate match: {match_id}")
            )

    # --------------------------------------
    # 2. Valid dates
    # --------------------------------------

    schedule["parsed_date"] = pd.to_datetime(
        schedule["date"],
        errors="coerce"
    )

    invalid_dates = schedule[
        schedule["parsed_date"].isna()
    ]

    for match_id in invalid_dates["match_id"].astype(str):
        errors.append(
            make_error(
                "invalid_date",
                f"Match {match_id} has an invalid or missing date"
            )
        )

    start_date = pd.Timestamp(TOURNAMENT_START_DATE)

    end_date = start_date + pd.Timedelta(
        days=NUMBER_OF_DAYS - 1
    )

    outside_period = schedule[
        schedule["parsed_date"].notna()
        & (
            (schedule["parsed_date"] < start_date)
            | (schedule["parsed_date"] > end_date)
        )
    ]

    for match_id in outside_period["match_id"].astype(str):
        errors.append(
            make_error(
                "outside_period",
                f"Match {match_id} is outside the tournament period"
            )
        )

    # --------------------------------------
    # 3. Valid time slots
    # --------------------------------------

    invalid_times = schedule[
        ~schedule["time"].isin(TIME_SLOTS)
    ]

    for match_id in invalid_times["match_id"].astype(str):
        errors.append(
            make_error(
                "invalid_time_slot",
                f"Match {match_id} has an invalid time slot"
            )
        )

    # --------------------------------------
    # 4. Valid venues
    # --------------------------------------

    invalid_venues = schedule[
        ~schedule["venue"].isin(VENUES)
    ]

    for match_id in invalid_venues["match_id"].astype(str):
        errors.append(
            make_error(
                "invalid_venue",
                f"Match {match_id} has an invalid venue"
            )
        )

    # --------------------------------------
    # 5. Build match start times
    # --------------------------------------

    match_starts = {}

    for _, match in schedule.iterrows():

        if pd.isna(match["parsed_date"]):
            continue

        if pd.isna(match["time"]) or match["time"] not in TIME_SLOTS:
            continue

        try:

            match_starts[str(match["match_id"])] = datetime.strptime(
                f'{match["parsed_date"].strftime("%Y-%m-%d")} {match["time"]}',
                "%Y-%m-%d %H:%M"
            )

        except (ValueError, TypeError):
            continue

    # --------------------------------------
    # 6. Venue conflicts
    # --------------------------------------

    valid_schedule = schedule[
        schedule["parsed_date"].notna()
        & schedule["time"].isin(TIME_SLOTS)
        & schedule["venue"].isin(VENUES)
    ].copy()

    valid_schedule["match_day"] = (
        valid_schedule["parsed_date"].dt.normalize()
    )

    venue_conflicts = valid_schedule[
        valid_schedule.duplicated(
            subset=["match_day", "time", "venue"],
            keep=False
        )
    ]


    for (day, time_slot, venue), group in venue_conflicts.groupby(
        ["match_day", "time", "venue"]
    ):

        slot_match_ids = sorted(
            group["match_id"].astype(str).unique().tolist()
        )

        for match1, match2 in combinations(slot_match_ids, 2):

            errors.append(
                make_error(
                    "venue_conflict",
                    f"Venue conflict: {match1} and {match2} share venue "
                    f"{venue} on {day.strftime('%Y-%m-%d')} at {time_slot}"
                )
            )

    # --------------------------------------
    # 7. Team conflicts
    # --------------------------------------

    fixture_lookup = {
        str(fixture["match_id"]): fixture
        for _, fixture in fixtures.iterrows()
    }

    team_matches = {}

    for match_id, start_time in match_starts.items():

        fixture = fixture_lookup.get(match_id)

        if fixture is None:
            continue

        for team in [fixture["team1"], fixture["team2"]]:

            if pd.isna(team):
                continue

            team = str(team)

            # Skip unresolved knockout winners

            if team.startswith("Winner_"):
                continue

            team_matches.setdefault(team, []).append(
                (match_id, start_time)
            )

    team_conflicts = []

    match_duration = timedelta(
        hours=MATCH_DURATION_HOURS
    )

    for team, matches in team_matches.items():

        for i in range(len(matches)):

            match1, start1 = matches[i]

            end1 = start1 + match_duration

            for j in range(i + 1, len(matches)):

                match2, start2 = matches[j]

                end2 = start2 + match_duration

                if start1 < end2 and start2 < end1:

                    team_conflicts.append(
                        (team, match1, match2)
                    )

    for team, match1, match2 in team_conflicts:
        errors.append(
            make_error(
                "team_conflict",
                f"Team conflict: {team} is in both {match1} and {match2} "
                "at overlapping times"
            )
        )

    # ======================================
    # 8. Dependencies and 72-hour rest
    # ======================================

    required_rest_hours = MINIMUM_REST_DAYS * 24

    for _, fixture in fixtures.iterrows():

        match_id = str(fixture["match_id"])

        if pd.isna(fixture["depends_on"]):
            continue

        dependencies = str(fixture["depends_on"]).strip()

        if not dependencies:
            continue

        if match_id not in match_starts:
            continue

        current_start = match_starts[match_id]

        for dependency in dependencies.split(","):

            dependency = dependency.strip()

            if dependency not in expected_matches:

                errors.append(
                    make_error(
                        "invalid_dependency",
                        f"{match_id} has an invalid dependency: "
                        f"{dependency}."
                    )
                )

                continue

            if dependency not in match_starts:

                errors.append(
                    make_error(
                        "dependency_not_scheduled",
                        f"{match_id} depends on {dependency}, "
                        "which has no valid scheduled date and time."
                    )
                )

                continue

            previous_start = match_starts[dependency]

            previous_end = previous_start + match_duration

            # Check knockout dependency

            if current_start <= previous_start:

                errors.append(
                    make_error(
                        "dependency_order",
                        f"Knockout dependency violation: {match_id} "
                        f"is scheduled before {dependency}."
                    )
                )

            # Check minimum rest

            rest_hours = (
                current_start - previous_end
            ).total_seconds() / 3600

            if rest_hours < required_rest_hours:

                errors.append(
                    make_error(
                        "rest_violation",
                        f"Insufficient rest between {dependency} "
                        f"and {match_id}: {rest_hours:.1f} hours. "
                        f"Required: {required_rest_hours} hours."
                    )
                )

    # ======================================
    # 9. DISPLAY RESULTS
    # ======================================

    if verbose:

        print("\n========== SCHEDULE VALIDATION ==========")

        if errors:

            print("Validation result: FAILED")

            for i, error in enumerate(errors, start=1):
                print(f"{i}. {error['message']}")

        else:

            print("Validation result: PASSED")
            print("All scheduling checks passed.")

        print("\nTotal matches checked:", len(schedule))
        print("Total violations:", len(errors))

    return errors


# ==========================================
# 10. TESTING
# ==========================================

if __name__ == "__main__":

    validate_schedule()