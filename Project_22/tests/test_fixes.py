import random

from src.evaluator import evaluate_schedule
from src.representation import generate_baseline_chromosome, chromosome_to_dataframe, repair_chromosome
from src.schedule import get_tournament_dates
from src.validation import load_fixtures, validate_schedule
from tests.test_valid_schedule import create_valid_test_schedule


def test_repair_chromosome_returns_valid_schedules():
    base, dates = generate_baseline_chromosome(), get_tournament_dates()
    for seed in range(50):
        random.seed(seed)
        broken = {m: {**g, "date": random.choice(dates)} for m, g in base.items()}
        fixed = chromosome_to_dataframe(repair_chromosome(broken, dates))
        assert not validate_schedule(fixed, load_fixtures(), verbose=False)


def test_unreadable_date_is_penalised_not_crashing():
    schedule = create_valid_test_schedule()
    schedule.loc[0, "date"] = "abc"
    result = evaluate_schedule(schedule, load_fixtures(), verbose=False)
    assert not result["valid"] and result["total_penalty"] >= 10000
