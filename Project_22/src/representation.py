
import random
import pandas as pd
from src.problem_config import FIXTURES_PATH, VENUES, TIME_SLOTS
from src.validation import validate_schedule
from src.schedule import get_tournament_dates

# 1. CHROMOSOME REPRESENTATION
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

# 2. INITIAL POPULATION GENERATION
# We need to create a starting pool of schedules for the GA to evolve.

def generate_random_chromosome(valid_dates, require_dependencies=False):
    """
    Generates a single random schedule (chromosome).
    """
    fixtures = pd.read_csv(FIXTURES_PATH).to_dict('records')
    chromosome = {}
    
    # To help satisfy constraints, we can sort by round to assign dates in order
    # For simplicity, we just randomly assign valid options to each match.
    for match in fixtures:
        match_id = str(match["match_id"])
        chromosome[match_id] = {
            "date": random.choice(valid_dates),
            "time": random.choice(TIME_SLOTS),
            "venue": random.choice(VENUES)
        }
        
    return chromosome

def generate_initial_population(population_size, valid_dates):
    """Generates a full population of random chromosomes."""
    population = []
    for _ in range(population_size):
        population.append(generate_random_chromosome(valid_dates))
    return population

# 3. SCHEDULE REPAIR HELPERS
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

def repair_chromosome(chromosome, valid_dates, max_attempts=10):
    """
    Runs the repair functions until the chromosome passes validation.
    """
    for _ in range(max_attempts):
        chromosome, v_repaired = repair_venue_conflicts(chromosome, valid_dates)
        chromosome, d_repaired = repair_dependencies(chromosome, valid_dates)
        
        if not v_repaired and not d_repaired:
            break # Stop if no more repairs were made
            
    return chromosome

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

def generate_mixed_population(population_size, valid_dates):
    """
    Creates a population that includes 1 perfect baseline schedule 
    and the rest random schedules. This is a common GA initialization strategy.
    """
    population = []
    
    # 1. Add the perfect baseline
    population.append(generate_baseline_chromosome())
    
    # 2. Fill the rest with random schedules
    for _ in range(population_size - 1):
        population.append(generate_random_chromosome(valid_dates))
        
    return population