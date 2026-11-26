import pandas as pd
from src.problem_config import FIXTURES_PATH
from src.representation import (generate_baseline_chromosome, generate_random_chromosome, chromosome_to_dataframe,)
from src.schedule import get_tournament_dates
from src.evaluator import evaluate_schedule
from src.penalty_calculator import WEIGHT_HARD_VIOLATION

fixtures = pd.read_csv(FIXTURES_PATH)

print("\n--------- TEST 1: BASELINE ----------")
baseline_chromosome = generate_baseline_chromosome()
baseline = chromosome_to_dataframe(baseline_chromosome)
baseline_result = evaluate_schedule(baseline, fixtures, verbose=True)

print("\n-------- TEST 2: RANDOM ------------")
valid_dates = get_tournament_dates()
random_chromosome = generate_random_chromosome(valid_dates)
random_schedule = chromosome_to_dataframe(random_chromosome)
random_result = evaluate_schedule(random_schedule, fixtures, verbose=True)

print("\n-------- TEST 3: INVALID ----------")
invalid_schedule = baseline.copy()
invalid_schedule.loc[1, "date"] = invalid_schedule.loc[0, "date"]
invalid_schedule.loc[1, "time"] = invalid_schedule.loc[0, "time"]
invalid_schedule.loc[1, "venue"] = invalid_schedule.loc[0, "venue"]
invalid_result = evaluate_schedule(invalid_schedule, fixtures, verbose=True)

print("\n-------- COMPARISON --------")
for name, result in [("Baseline", baseline_result),
                     ("Random", random_result),
                     ("Invalid", invalid_result)]:
    print(f"{name}: valid={result['valid']}, "
          f"total_penalty={result['total_penalty']}, "
          f"fitness={result['fitness']:.6f}")

print("\n--------- TEST 5: ASSERTIONS ---------")

for name, r in [("baseline", baseline_result), ("random", random_result), ("invalid", invalid_result)]:
    print(name, "| soft:", r["soft_penalty"], "| hard:", r["hard_penalty"],
          "| rest:", r["rest_penalty"], "| total:", r["total_penalty"])

assert baseline_result["valid"], "Baseline schedule should be valid."

assert not invalid_result["valid"], "Invalid schedule should fail validation."
assert invalid_result["hard_violation_count"] > 0, "Invalid schedule should have hard violations."
assert invalid_result["violation_breakdown"]["venue_conflicts"] >= 1, \
    "Venue conflict not categorized correctly — check keywords"

assert baseline_result["total_penalty"] < invalid_result["total_penalty"], \
    "Valid baseline should have lower penalty than invalid schedule."

assert baseline_result["fitness"] > invalid_result["fitness"], \
    "Baseline should have higher fitness than invalid schedule."

for name, result in [("baseline", baseline_result),
                     ("random", random_result),
                     ("invalid", invalid_result)]:
    soft_sum = (result["preferred_venue_penalty"]
                + result["venue_distribution_penalty"]
                + result["daily_distribution_penalty"]
                + result["kickoff_balance_penalty"]
                + result["rest_penalty"])
    assert abs(soft_sum - result["soft_penalty"]) < 1e-9, f"{name}: soft parts don't sum to soft_penalty."
    assert abs(result["soft_penalty"] + result["hard_penalty"] - result["total_penalty"]) < 1e-9, \
        f"{name}: soft + hard != total."
    assert sum(result["violation_breakdown"].values()) == result["hard_violation_count"], \
        f"{name}: violation breakdown doesn't match hard_violation_count."

assert any(r["soft_penalty"] > 0 for r in (baseline_result, random_result, invalid_result)), \
    "All soft penalties are 0 - check the penalty keys / weights."

assert invalid_result["hard_penalty"] > baseline_result["soft_penalty"], \
    "Hard violation weight is too small compared with soft penalties."

assert random_result["soft_penalty"] < WEIGHT_HARD_VIOLATION, \
    "Soft penalty is large enough to rival a hard violation; rescale the weights."

print("All evaluator tests passed!")