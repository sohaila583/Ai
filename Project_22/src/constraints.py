
from collections import Counter
from datetime import datetime, timedelta

import pandas as pd

from .problem_config import (
    VENUES,
    TIME_SLOTS,
    MINIMUM_REST_DAYS,
    MATCH_DURATION_HOURS,
    FIXTURES_PATH,
    PROJECT_ROOT,
    generate_team_preferred_venues
)

from .penalty_calculator import calculate_total_penalty


# ==========================================
# 1. CONSTRAINT DEFINITIONS
# ==========================================

HARD_CONSTRAINTS = [
    "Every match must be scheduled exactly once.",
    "Every match must have a valid date, time, and venue.",
    "A venue cannot host two matches at the same time.",
    "A team cannot play two matches at the same time.",
    "Knockout matches must respect their dependencies.",
    "Every advancing team must have at least 72 hours of rest."
]

SOFT_CONSTRAINTS = [
    "Teams should preferably play at their assigned preferred stadium.",
    "Matches should be distributed across venues.",
    "Matches should be distributed across tournament days."
]


# ==========================================
# 2. CONSTRAINT CHECKING FUNCTIONS
# ==========================================

# Venue conflicts

def check_venue_conflicts(schedule):

    conflicts = []
    seen = set()

    for match in schedule:

        key = (
            match["date"],
            match["time"],
            match["venue"]
        )

        if key in seen:
            conflicts.append(match["match_id"])

        seen.add(key)

    return conflicts


# Team conflicts


def check_team_conflicts(schedule, fixtures):

    conflicts = []

    fixture_lookup = {
        str(fixture["match_id"]): fixture
        for fixture in fixtures
    }

    team_matches = {}

    match_duration = timedelta(
        hours=MATCH_DURATION_HOURS
    )

    for match in schedule:

        match_id = str(match["match_id"])

        if match_id not in fixture_lookup:
            continue

        fixture = fixture_lookup[match_id]

        start_time = datetime.strptime(
            f'{match["date"]} {match["time"]}',
            "%Y-%m-%d %H:%M"
        )

        end_time = start_time + match_duration

        for team in [fixture["team1"], fixture["team2"]]:

            if pd.isna(team):
                continue

            team = str(team)

            if team.startswith("Winner_"):
                continue

            team_matches.setdefault(team, []).append(
                (match_id, start_time, end_time)
            )

    for team, matches in team_matches.items():

        for i in range(len(matches)):

            match1, start1, end1 = matches[i]

            for j in range(i + 1, len(matches)):

                match2, start2, end2 = matches[j]

                if start1 < end2 and start2 < end1:

                    conflicts.append(
                        (team, match1, match2)
                    )

    return conflicts



# Minimum 72-hour rest


def check_minimum_rest(schedule, fixtures):

    violations = []

    schedule_lookup = {
        match["match_id"]: match
        for match in schedule
    }

    fixture_lookup = {
        fixture["match_id"]: fixture
        for fixture in fixtures
    }

    required_hours = MINIMUM_REST_DAYS * 24

    for match_id, fixture in fixture_lookup.items():

        dependencies = fixture["depends_on"]

        if not isinstance(dependencies, str) or not dependencies.strip():
            continue

        current_match = schedule_lookup.get(match_id)

        if current_match is None:
            continue

        current_start = datetime.strptime(
            f'{current_match["date"]} {current_match["time"]}',
            "%Y-%m-%d %H:%M"
        )

        for dependency in dependencies.split(","):

            dependency = dependency.strip()

            previous_match = schedule_lookup.get(dependency)

            if previous_match is None:
                continue

            previous_start = datetime.strptime(
                f'{previous_match["date"]} {previous_match["time"]}',
                "%Y-%m-%d %H:%M"
            )

            previous_end = previous_start + timedelta(
                hours=MATCH_DURATION_HOURS
            )

            rest_hours = (
                current_start - previous_end
            ).total_seconds() / 3600

            if rest_hours < required_hours:

                violations.append({
                    "previous_match": dependency,
                    "next_match": match_id,
                    "rest_hours": rest_hours,
                    "required_hours": required_hours
                })

    return violations



# Preferred venue violations

def check_preferred_venue_violations(
    schedule,
    fixtures,
    preferred_venues
):

    violations = []

    fixture_lookup = {
        fixture["match_id"]: fixture
        for fixture in fixtures
    }
    for match in schedule:

        match_id = match["match_id"]

        if match_id not in fixture_lookup:
            continue

        fixture = fixture_lookup[match_id]

        assigned_venue = match["venue"]

        for team in [fixture["team1"], fixture["team2"]]:

            if pd.isna(team):
                continue

            team = str(team)

            if team.startswith("Winner_"):
                continue

            preferred_venue = preferred_venues[team]

            if assigned_venue != preferred_venue:
                violations.append({
                    "match_id": match_id,
                    "team": team,
                    "assigned_venue": assigned_venue,
                    "preferred_venue": preferred_venue
                })

    return violations


# Venue distribution

def calculate_venue_distribution(schedule):

    counts = Counter(
        match["venue"]
        for match in schedule
    )

    return {
        venue: counts.get(venue, 0)
        for venue in VENUES
    }


# Daily distribution

def calculate_daily_distribution(schedule):

    return dict(
        Counter(
            match["date"]
            for match in schedule
        )
    )


# Complete constraint summary

def get_constraint_summary(schedule, fixtures, preferred_venues):

    return {
        "venue_conflicts": check_venue_conflicts(schedule),

        "team_conflicts": check_team_conflicts(
            schedule,
            fixtures
        ),

        "rest_violations": check_minimum_rest(
            schedule,
            fixtures
        ),

        "preferred_venue_violations": check_preferred_venue_violations(
            schedule,
            fixtures,
            preferred_venues
        ),

        "venue_distribution": calculate_venue_distribution(
            schedule
        ),

        "daily_distribution": calculate_daily_distribution(
            schedule
        )
    }


# ==========================================
# 3. TESTING
# ==========================================

if __name__ == "__main__":

    # Load data

    fixtures = pd.read_csv(
        FIXTURES_PATH
    ).to_dict("records")

    baseline_path = PROJECT_ROOT / "results" / "baseline_schedule.csv"

    schedule = pd.read_csv(
        baseline_path
    ).to_dict("records")

    preferred_venues = generate_team_preferred_venues()

    # Get constraint summary

    summary = get_constraint_summary(
        schedule,
        fixtures,
        preferred_venues
    )

    # Display constraint definitions

    print("\n========== HARD CONSTRAINTS ==========")

    for i, constraint in enumerate(HARD_CONSTRAINTS, start=1):
        print(f"{i}. {constraint}")

    print("\n========== SOFT CONSTRAINTS ==========")

    for i, constraint in enumerate(SOFT_CONSTRAINTS, start=1):
        print(f"{i}. {constraint}")

    print("\nMinimum rest days:", MINIMUM_REST_DAYS)
    print("Available time slots:", TIME_SLOTS)
    print("Available venues:", len(VENUES))

    # Test 72-hour rest

    print("\n========== 72-HOUR REST TEST ==========")

    rest_violations = summary["rest_violations"]

    print("Total violations:", len(rest_violations))

    for violation in rest_violations:
        print(violation)

    # Test preferred venues

    print("\n========== PREFERRED VENUE TEST ==========")

    venue_violations = summary["preferred_venue_violations"]

    print("Total violations:", len(venue_violations))

    for violation in venue_violations:
        print(violation)

    # Calculate soft penalties

    penalties = calculate_total_penalty(
        schedule,
        fixtures,
        venue_violations
    )

    print("\n========== BASELINE PENALTIES ==========")

    for name, value in penalties.items():
        print(f"{name}: {value}")
