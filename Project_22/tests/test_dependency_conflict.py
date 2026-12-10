import pandas as pd

from src.problem_config import FIXTURES_PATH
from src.validation import validate_schedule
from tests.test_valid_schedule import create_valid_test_schedule


def test_dependency_conflict():

    schedule = create_valid_test_schedule()
    fixtures = pd.read_csv(FIXTURES_PATH)

    # Move a later-round match before its required predecessor matches
    schedule.loc[schedule["match_id"] == "M9", "date"] = "2027-06-14"

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    assert len(errors) > 0