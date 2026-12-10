from collections import Counter
from datetime import datetime, timedelta
import math
from src.problem_config import (VENUES,TIME_SLOTS,MINIMUM_REST_DAYS,MATCH_DURATION_HOURS,)

WEIGHT_PREFERRED_VENUE = 10
WEIGHT_VENUE_DISTRIBUTION = 5
WEIGHT_DAILY_DISTRIBUTION = 5
WEIGHT_KICKOFF_BALANCE = 5
WEIGHT_REST_SHORTAGE = 2

WEIGHT_HARD_VIOLATION = 10000

REST_AGGREGATION = "sum"

def _to_start_datetime(date, time):
    
    if hasattr(date, "strftime"):
        date = date.strftime("%Y-%m-%d")
    else:
        date = str(date)[:10]
    return datetime.strptime(f"{date} {str(time)[:5]}", "%Y-%m-%d %H:%M")


def _parse_dependencies(dependencies):

    if dependencies is None:
        return []
    
    if isinstance(dependencies, float):
        if math.isnan(dependencies):
            return []
        return [str(int(dependencies))]
    
    if isinstance(dependencies, int):
        return [str(dependencies)]
    
    if isinstance(dependencies, str):
        parts = [d.strip() for d in dependencies.split(",") if d.strip()]
        result = []
        for p in parts:
            try:
                result.append(str(int(float(p))))
            except ValueError:
                result.append(p)
        return result
    
    if isinstance(dependencies, (list, tuple, set)):
        result = []
        for d in dependencies:
            result.extend(_parse_dependencies(d))
        return result
    
    return [str(dependencies)]


def count_violations(violations):

    if violations is None:
        return 0
    
    if isinstance(violations, bool):
        return int(violations)
    
    if isinstance(violations, (int, float)):
        return int(violations)
    return len(violations)


def calculate_preferred_venue_penalty(violations):
    
    return count_violations(violations) * WEIGHT_PREFERRED_VENUE


def calculate_venue_distribution_penalty(schedule, venues=None):

    venues = VENUES if venues is None else venues
    counts = Counter(match["venue"] for match in schedule)
    ideal = len(schedule) / len(venues) if venues else 0
    penalty = sum(abs(counts.get(venue, 0) - ideal) for venue in venues)
    return penalty * WEIGHT_VENUE_DISTRIBUTION


def calculate_daily_distribution_penalty(schedule, valid_dates):
    
    counts = Counter(match["date"] for match in schedule)
    ideal = len(schedule) / len(valid_dates) if valid_dates else 0
    penalty = sum(abs(counts.get(date, 0) - ideal) for date in valid_dates)
    return penalty * WEIGHT_DAILY_DISTRIBUTION


def calculate_kickoff_balance_penalty(schedule, time_slots=None):

    time_slots = TIME_SLOTS if time_slots is None else time_slots
    counts = Counter(match["time"] for match in schedule)
    ideal = len(schedule) / len(time_slots) if time_slots else 0
    penalty = sum(abs(counts.get(slot, 0) - ideal) for slot in time_slots)
    return penalty * WEIGHT_KICKOFF_BALANCE


def calculate_rest_penalty(schedule, fixtures, min_rest_days=None, match_duration_hours=None):

    min_rest_days = MINIMUM_REST_DAYS if min_rest_days is None else min_rest_days
    match_duration_hours = MATCH_DURATION_HOURS if match_duration_hours is None else match_duration_hours
    
    schedule_lookup = {str(match["match_id"]): match for match in schedule}
    required_hours = min_rest_days * 24
    total_shortage = 0

    for fixture in fixtures:
        match_id = str(fixture["match_id"])
        current_match = schedule_lookup.get(match_id)
        if current_match is None:
            continue

        try:
            current_start = _to_start_datetime(current_match["date"], current_match["time"])
        except ValueError:
            continue  # already counted as a hard violation by the validator

        shortages = []
        for dependency in _parse_dependencies(fixture.get("depends_on")):
            previous_match = schedule_lookup.get(dependency)
            if previous_match is None:
                continue

            try:
                previous_start = _to_start_datetime(previous_match["date"], previous_match["time"])
            except ValueError:
                continue
            previous_end = previous_start + timedelta(hours=match_duration_hours)
            rest_hours = (current_start - previous_end).total_seconds() / 3600
            shortages.append(max(0, required_hours - rest_hours))

        if shortages:
            total_shortage += max(shortages) if REST_AGGREGATION == "max" else sum(shortages)

    return (total_shortage / 24) * WEIGHT_REST_SHORTAGE


def calculate_fitness(total_penalty):
    
    return 1 / (1 + total_penalty)


def calculate_total_penalty(schedule, fixtures, preferred_venue_violations, valid_dates, hard_violation_count=0,
                            venues=None, time_slots=None, min_rest_days=None, match_duration_hours=None):
    
    preferred_venue_penalty = calculate_preferred_venue_penalty(preferred_venue_violations)
    venue_distribution_penalty = calculate_venue_distribution_penalty(schedule, venues)
    daily_distribution_penalty = calculate_daily_distribution_penalty(schedule, valid_dates)
    kickoff_balance_penalty = calculate_kickoff_balance_penalty(schedule, time_slots)
    rest_penalty = calculate_rest_penalty(schedule, fixtures, min_rest_days, match_duration_hours)

    soft_penalty = (preferred_venue_penalty + venue_distribution_penalty+ daily_distribution_penalty+ kickoff_balance_penalty+ rest_penalty)
    hard_penalty = hard_violation_count * WEIGHT_HARD_VIOLATION
    total_penalty = soft_penalty + hard_penalty

    return {
        "preferred_venue_penalty": preferred_venue_penalty,
        "venue_distribution_penalty": venue_distribution_penalty,
        "daily_distribution_penalty": daily_distribution_penalty,
        "kickoff_balance_penalty": kickoff_balance_penalty,
        "rest_penalty": rest_penalty,
        "soft_penalty": soft_penalty,
        "hard_penalty": hard_penalty,
        "hard_violation_count": hard_violation_count,
        "total_penalty": total_penalty,
        "fitness": calculate_fitness(total_penalty),
    }