
from  tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()

    # Give M1 an invalid venue
    schedule.loc[
        schedule["match_id"] == "M1", "venue"
    ] = "Invalid Stadium"

    # Give M2 an invalid time
    schedule.loc[
        schedule["match_id"] == "M2", "time"
    ] = "12:00"

    print("\n========== INVALID VENUE AND TIME TEST ==========")

    print(
        schedule[schedule["match_id"].isin(["M1", "M2"])].to_string(index=False)
    )

    fixtures = load_fixtures()

    validate_schedule(schedule, fixtures)
