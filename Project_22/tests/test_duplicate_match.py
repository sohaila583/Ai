import pandas as pd

from src.problem_config import FIXTURES_PATH
from src.validation import validate_schedule
from tests.test_valid_schedule import create_valid_test_schedule


def test_duplicate_match():

    schedule = create_valid_test_schedule()
    fixtures = pd.read_csv(FIXTURES_PATH)

    duplicate = schedule[schedule["match_id"] == "M1"].copy()
    schedule = pd.concat([schedule, duplicate], ignore_index=True)

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    assert len(errors) > 0