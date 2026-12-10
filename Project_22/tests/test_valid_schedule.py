import pandas as pd

from src.problem_config import VENUES
from src.validation import load_fixtures, validate_schedule


MATCH_DATES = {
    "M1": "2027-06-14",
    "M2": "2027-06-14",
    "M3": "2027-06-14",
    "M4": "2027-06-14",
    "M5": "2027-06-15",
    "M6": "2027-06-15",
    "M7": "2027-06-15",
    "M8": "2027-06-15",
    "M9": "2027-06-19",
    "M10": "2027-06-19",
    "M11": "2027-06-20",
    "M12": "2027-06-20",
    "M13": "2027-06-24",
    "M14": "2027-06-24",
    "M15": "2027-06-29"
}


def create_valid_test_schedule():

    fixtures = load_fixtures()

    schedule = []

    for i, match_id in enumerate(fixtures["match_id"]):

        schedule.append({
            "match_id": match_id,
            "date": MATCH_DATES[str(match_id)],
            "time": "15:00",
            "venue": VENUES[i % len(VENUES)]
        })

    return pd.DataFrame(schedule)


def test_valid_schedule():

    schedule = create_valid_test_schedule()
    fixtures = load_fixtures()

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    assert len(errors) == 0