import pandas as pd
from src.validation import validate_schedule
from src.penalty_calculator import calculate_total_penalty, count_violations
from src.schedule import get_tournament_dates
from src.constraints import check_preferred_venue_violations
from src.problem_config import generate_team_preferred_venues


_CATEGORY_KEYWORDS = [
    ("rest_violations", ("rest_violation", "insufficient rest", "rest between", "rest period")),
    ("venue_conflicts", ("venue_conflict", "venue conflict", "stadium conflict")),
    ("team_conflicts", ("team_conflict", "team conflict")),
]


def _classify_error(text):
    text = text.lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(k in text for k in keywords):
            return category
    return "other_violations"


def categorize_validation_errors(validation_errors):
    
    counts = {
        "venue_conflicts": 0,
        "team_conflicts": 0,
        "rest_violations": 0,
        "other_violations": 0,
    }
    for error in validation_errors:
        if isinstance(error, dict):
            text = str(error.get("type") or error.get("message") or error)
        else:
            text = str(error)
        counts[_classify_error(text)] += 1
    return counts


def evaluate_schedule(schedule, fixtures, verbose=True):

    schedule_df = schedule.copy() if isinstance(schedule, pd.DataFrame) else pd.DataFrame(schedule)
    fixtures_df = fixtures.copy() if isinstance(fixtures, pd.DataFrame) else pd.DataFrame(fixtures)

    schedule_records = schedule_df.to_dict(orient="records")
    fixture_records = fixtures_df.to_dict(orient="records")

    if verbose:
        print("\n------------- SCHEDULE VALIDATION -------------")

    validation_errors = validate_schedule(schedule_df, fixtures_df, verbose=verbose)
    if validation_errors is None:
        validation_errors = []

    is_valid = len(validation_errors) == 0
    hard_violation_count = len(validation_errors)
    violation_breakdown = categorize_validation_errors(validation_errors)

    preferred_venues = generate_team_preferred_venues()
    preferred_venue_violations = check_preferred_venue_violations(schedule_records, fixture_records, preferred_venues)

    penalties = calculate_total_penalty(schedule_records, fixture_records, preferred_venue_violations, get_tournament_dates(), hard_violation_count,)

    preferred_venue_penalty = penalties["preferred_venue_penalty"]
    venue_distribution_penalty = penalties["venue_distribution_penalty"]
    daily_distribution_penalty = penalties["daily_distribution_penalty"]
    kickoff_balance_penalty = penalties["kickoff_balance_penalty"]
    rest_penalty = penalties["rest_penalty"]
    soft_penalty = penalties["soft_penalty"]
    hard_penalty = penalties["hard_penalty"]
    total_penalty = penalties["total_penalty"]
    fitness = penalties["fitness"]

    if verbose:
        print("\n------------- SCHEDULE EVALUATION -------------")
        print(f"Valid schedule: {is_valid}")

        print("\n--- Hard Constraint Violations ---")
        print(f"Total hard violations: {hard_violation_count}")
        for name, value in violation_breakdown.items():
            print(f"  {name}: {value}")

        print("\n--- Soft Constraint Penalties ---")
        print(f"preferred_venue_penalty: {preferred_venue_penalty} "
              f"({count_violations(preferred_venue_violations)} violations)")
        print(f"venue_distribution_penalty: {venue_distribution_penalty}")
        print(f"daily_distribution_penalty: {daily_distribution_penalty}")
        print(f"kickoff_balance_penalty: {kickoff_balance_penalty}")
        print(f"rest_penalty: {rest_penalty}")

        print("\n--- Soft Penalty ---")
        print(f"Soft penalty: {soft_penalty}")

        print("\n--- Hard Penalty ---")
        print(f"Hard penalty: {hard_penalty}")

        print("\n--- Final Score ---")
        print(f"Total penalty: {total_penalty}")
        print(f"Fitness: {fitness:.6f}")

    return {
        "valid": is_valid,
        "validation_errors": validation_errors,
        "hard_violation_count": hard_violation_count,
        "violation_breakdown": violation_breakdown,
        "preferred_venue_violations": preferred_venue_violations,
        "preferred_venue_violation_count": count_violations(preferred_venue_violations),
        "preferred_venue_penalty": preferred_venue_penalty,
        "venue_distribution_penalty": venue_distribution_penalty,
        "daily_distribution_penalty": daily_distribution_penalty,
        "kickoff_balance_penalty": kickoff_balance_penalty,
        "rest_penalty": rest_penalty,
        "soft_penalty": soft_penalty,
        "hard_penalty": hard_penalty,
        "total_penalty": total_penalty,
        "fitness": fitness,
        "penalties": penalties,
    }