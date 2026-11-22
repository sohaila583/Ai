import pandas as pd
from tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()

    # Duplicate M1
    duplicate = schedule[schedule["match_id"] == "M1"].copy()

    schedule = pd.concat(
        [schedule, duplicate],
        ignore_index=True
    )

    print("\n========== DUPLICATE MATCH TEST ==========")

    print(
        schedule[schedule["match_id"] == "M1"].to_string(index=False)
    )

    fixtures = load_fixtures()

    validate_schedule(schedule, fixtures)
