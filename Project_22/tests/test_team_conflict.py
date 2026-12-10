import pandas as pd

from src.problem_config import FIXTURES_PATH
from src.validation import validate_schedule
from tests.test_valid_schedule import create_valid_test_schedule


def test_team_conflict():

    schedule = create_valid_test_schedule()
    fixtures = pd.read_csv(FIXTURES_PATH)

    fixtures.loc[fixtures["match_id"] == "M2", "team1"] = (
        fixtures.loc[fixtures["match_id"] == "M1", "team1"].iloc[0]
    )

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    assert len(errors) > 0