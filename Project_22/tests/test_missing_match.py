
from tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()

    # Remove M15 from the schedule
    schedule = schedule[schedule["match_id"] != "M15"]

    print("\n========== MISSING MATCH TEST ==========")

    print("Total scheduled matches:", len(schedule))

    fixtures = load_fixtures()

    validate_schedule(schedule, fixtures)
