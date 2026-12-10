import pandas as pd

from src.problem_config import FIXTURES_PATH
from src.validation import validate_schedule
from tests.test_valid_schedule import create_valid_test_schedule


def test_venue_conflict():

    schedule = create_valid_test_schedule()
    fixtures = pd.read_csv(FIXTURES_PATH)

    schedule.loc[1, "venue"] = schedule.loc[0, "venue"]

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    assert len(errors) > 0