
from tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()

    # Deliberately create a venue conflict
    schedule.loc[schedule["match_id"] == "M2", "venue"] = (
        schedule.loc[schedule["match_id"] == "M1", "venue"].iloc[0]
    )

    print("\n========== VENUE CONFLICT TEST ==========")
    print(schedule[schedule["match_id"].isin(["M1", "M2"])].to_string(index=False))

    fixtures = load_fixtures()

    validate_schedule(schedule, fixtures)
