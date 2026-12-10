import random
from copy import deepcopy
import pandas as pd
from src.problem_config import FIXTURES_PATH, VENUES, TIME_SLOTS
from src.validation import validate_schedule
from src.schedule import get_tournament_dates

# Chromosome representation
# We define how a schedule is mapped into a genetic structure (dictionary).

def create_empty_chromosome():
    """Creates an empty dictionary to hold the schedule."""
    fixtures = pd.read_csv(FIXTURES_PATH)
    return {str(mid): {} for mid in fixtures["match_id"]}

def chromosome_to_dataframe(chromosome):
    """Converts the dictionary chromosome to a pandas DataFrame for validation."""
    schedule_list = []
    for match_id, details in chromosome.items():
        if details: # Ensure the match has been scheduled
            schedule_list.append({
                "match_id": match_id,
                "date": details["date"],
                "time": details["time"],
                "venue": details["venue"]
            })
    return pd.DataFrame(schedule_list)


# Initial population generation

def generate_mixed_population(population_size, valid_dates):
    """
    Creates an initial population containing:
    1. One valid baseline chromosome.
    2. Randomly generated chromosomes.
    """

    baseline = generate_baseline_chromosome()

    population = [deepcopy(baseline)]

    seen = {
        str(sorted(
            (mid, details["date"], details["time"], details["venue"])
            for mid, details in baseline.items()
        ))
    }

    attempts = 0
    max_attempts = population_size * 100

    while len(population) < population_size and attempts < max_attempts:

        chromosome = generate_random_chromosome(baseline)

        signature = str(sorted(
            (mid, details["date"], details["time"], details["venue"])
            for mid, details in chromosome.items()
        ))

        attempts += 1

        if signature in seen:
            continue

        schedule = chromosome_to_dataframe(chromosome)

        errors = validate_schedule(schedule, verbose=False)

        if not errors:
            population.append(chromosome)
            seen.add(signature)

    if len(population) < population_size:
        raise RuntimeError(
            f"Could only generate {len(population)} valid individuals "
            f"out of {population_size}."
        )

    return population


def generate_random_chromosome(baseline):
    """
    Generates a random schedule using baseline dates
    and randomly assigned time slots and venues.
    """

    chromosome = deepcopy(baseline)

    matches_by_date = {}

    for match_id, details in chromosome.items():

        date = details["date"]

        matches_by_date.setdefault(date, []).append(match_id)

    available_combinations = [
        (time, venue)
        for time in TIME_SLOTS
        for venue in VENUES
    ]

    for date, match_ids in matches_by_date.items():

        random_combinations = random.sample(
            available_combinations,
            len(match_ids)
        )

        for match_id, (time, venue) in zip(
            match_ids, random_combinations
        ):

            chromosome[match_id]["time"] = time
            chromosome[match_id]["venue"] = venue

    return chromosome


# Schedule repair helpers
# Random generation will likely break constraints. We need helpers to fix them.

def repair_venue_conflicts(chromosome, valid_dates):
    """
    Repairs venue conflicts by shifting matches to a new random venue/time.
    """
    repaired = False
    
    # Group matches by (date, time, venue)
    slots = {}
    for match_id, details in chromosome.items():
        slot_key = (details["date"], details["time"], details["venue"])
        if slot_key not in slots:
            slots[slot_key] = []
        slots[slot_key].append(match_id)
        
    # If more than one match is in the same slot, fix the extras
    for slot, match_ids in slots.items():
        if len(match_ids) > 1:
            for i in range(1, len(match_ids)):
                match_id = match_ids[i]
                chromosome[match_id]["venue"] = random.choice(VENUES)
                chromosome[match_id]["time"] = random.choice(TIME_SLOTS)
                repaired = True
                
    return chromosome, repaired

def repair_dependencies(chromosome, valid_dates):
    """
    Ensures a knockout match happens AFTER the matches it depends on.
    """
    fixtures = pd.read_csv(FIXTURES_PATH).to_dict('records')
    fixture_lookup = {str(f["match_id"]): f for f in fixtures}
    repaired = False
    
    # Very basic repair: If M9 (QF) is before M1/M2 (R16), swap their dates
    # (A full GA will handle this more elegantly, but this gives the GA a valid starting point)
    for match_id, fixture in fixture_lookup.items():
        depends_on = fixture.get("depends_on")
        if pd.isna(depends_on) or not depends_on:
            continue
            
        deps = [d.strip() for d in str(depends_on).split(",")]
        
        match_date = chromosome[match_id]["date"]
        
        for dep in deps:
            dep_date = chromosome[dep]["date"]
            # If the dependent match is earlier or on the same day, push it later
            if match_date <= dep_date:
                # Give it a random date later than the dependency
                later_dates = [d for d in valid_dates if d > dep_date]
                if later_dates:
                    chromosome[match_id]["date"] = random.choice(later_dates)
                    repaired = True
                    
    return chromosome, repaired

def repair_chromosome(chromosome, valid_dates, max_attempts=30):
    """
    Returns a repaired copy that satisfies all hard constraints, including
    venue conflicts, knockout order and minimum rest.
    (valid_dates is kept for compatibility.)
    """
    # Imported here because genetic_algorithm builds on the problem model.
    from src.genetic_algorithm import default_problem, repair

    return repair(chromosome, default_problem(), attempts=max_attempts)

def generate_baseline_chromosome():
    """
    Converts the valid baseline schedule into a chromosome.
    This gives the GA a 'perfect' starting point to mix with the random ones.
    """
    import os
    from src.problem_config import PROJECT_ROOT
    
    baseline_path = PROJECT_ROOT / "results" / "baseline_schedule.csv"
    
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(
            "baseline_schedule.csv not found. Run 'python -m src.baseline' first."
        )
        
    df = pd.read_csv(baseline_path)
    chromosome = {}
    
    for _, row in df.iterrows():
        match_id = str(row["match_id"])
        chromosome[match_id] = {
            "date": row["date"],
            "time": row["time"],
            "venue": row["venue"]
        }
        
    return chromosome

    