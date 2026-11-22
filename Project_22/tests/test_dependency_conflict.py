
from tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()
    fixtures = load_fixtures()

    # Make M9 happen before its predecessor matches
    schedule.loc[schedule["match_id"] == "M9", "date"] = "2027-06-14"

    schedule.loc[
    schedule["match_id"].isin(["M1", "M2"]), "date"
] = "2027-06-15"

    print("\n========== DEPENDENCY CONFLICT TEST ==========")

    print(
        schedule[schedule["match_id"].isin(["M1", "M2", "M9"])].to_string(index=False)
    )

    validate_schedule(schedule, fixtures)
