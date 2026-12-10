import pandas as pd
from src.problem_config import FIXTURES_PATH
from src.representation import (generate_baseline_chromosome, generate_random_chromosome, chromosome_to_dataframe,)
from src.schedule import get_tournament_dates
from src.evaluator import evaluate_schedule
from src.penalty_calculator import WEIGHT_HARD_VIOLATION
def test_evaluator():

    fixtures = pd.read_csv(FIXTURES_PATH)

    print("\nTest 1: baseline")
    baseline_chromosome = generate_baseline_chromosome()
    baseline = chromosome_to_dataframe(baseline_chromosome)
    baseline_result = evaluate_schedule(baseline, fixtures, verbose=True)

    print("\nTest 2: random")
    random_baseline_chromosome = generate_baseline_chromosome()
    random_chromosome = generate_random_chromosome(random_baseline_chromosome)
    random_schedule = chromosome_to_dataframe(random_chromosome)
    random_result = evaluate_schedule(random_schedule, fixtures, verbose=True)

    print("\nTest 3: invalid")
    invalid_schedule = baseline.copy()
    invalid_schedule.loc[1, "date"] = invalid_schedule.loc[0, "date"]
    invalid_schedule.loc[1, "time"] = invalid_schedule.loc[0, "time"]
    invalid_schedule.loc[1, "venue"] = invalid_schedule.loc[0, "venue"]
    invalid_result = evaluate_schedule(invalid_schedule, fixtures, verbose=True)

    print("\nComparison")
    for name, result in [("Baseline", baseline_result),
                         ("Random", random_result),
                         ("Invalid", invalid_result)]:
        print(f"{name}: valid={result['valid']}, "
              f"total_penalty={result['total_penalty']}, "
              f"fitness={result['fitness']:.6f}")

    assert baseline_result["valid"]
    assert not invalid_result["valid"]
    assert invalid_result["hard_violation_count"] > 0
    assert invalid_result["violation_breakdown"]["venue_conflicts"] >= 1

    assert baseline_result["total_penalty"] < invalid_result["total_penalty"]
    assert baseline_result["fitness"] > invalid_result["fitness"]

    for name, result in [("baseline", baseline_result),
                         ("random", random_result),
                         ("invalid", invalid_result)]:
        soft_sum = (
            result["preferred_venue_penalty"]
            + result["venue_distribution_penalty"]
            + result["daily_distribution_penalty"]
            + result["kickoff_balance_penalty"]
            + result["rest_penalty"]
        )
        assert abs(soft_sum - result["soft_penalty"]) < 1e-9
        assert abs(result["soft_penalty"] + result["hard_penalty"]
                   - result["total_penalty"]) < 1e-9
        assert sum(result["violation_breakdown"].values()) == result["hard_violation_count"]

    assert any(r["soft_penalty"] > 0 for r in
               (baseline_result, random_result, invalid_result))

    assert invalid_result["hard_penalty"] > baseline_result["soft_penalty"]
    assert random_result["soft_penalty"] < WEIGHT_HARD_VIOLATION

    print("All evaluator tests passed!")