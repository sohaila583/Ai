
import random
import statistics
from datetime import datetime, timedelta
from copy import deepcopy

import pandas as pd

from src.problem_config import (
    FIXTURES_PATH,
    MINIMUM_REST_DAYS,
    MATCH_DURATION_HOURS,
    POPULATION_SIZE,
    MAX_GENERATIONS,
    CROSSOVER_RATE,
    MUTATION_RATE,
    ELITISM_COUNT,
    PROJECT_ROOT,
    TIME_SLOTS,
    VENUES
)

from src.representation import (
    generate_mixed_population,
    chromosome_to_dataframe,
    repair_chromosome
)

from src.validation import validate_schedule
from src.evaluator import evaluate_schedule
from src.schedule import get_tournament_dates


# ============================================================
# 1. FITNESS EVALUATION
# ============================================================

def evaluate_chromosome(chromosome, fixtures):
    """
    Converts a chromosome into a schedule and evaluates its fitness.
    Higher fitness means a better solution.
    """

    schedule = chromosome_to_dataframe(chromosome)

    result = evaluate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    return result["fitness"]


def chromosome_key(chromosome):
    """
    Creates a unique, hashable representation of a chromosome.
    Used to avoid evaluating the same chromosome more than once.
    """

    return tuple(
        (
            match_id,
            gene["date"],
            gene["time"],
            gene["venue"]
        )
        for match_id, gene in sorted(chromosome.items())
    )


# ============================================================
# 2. CHROMOSOME VALIDATION
# ============================================================

def is_valid_chromosome(chromosome, fixtures):
    """
    Checks that the chromosome contains all matches
    and that its schedule passes the project validator.
    """

    expected_matches = set(
        fixtures["match_id"].astype(str)
    )

    actual_matches = set(chromosome.keys())

    # Every match must exist exactly once.
    if actual_matches != expected_matches:
        return False

    # Every match must have complete scheduling information.
    for match_id, details in chromosome.items():

        if not all(
            key in details
            for key in ("date", "time", "venue")
        ):
            return False

    schedule = chromosome_to_dataframe(chromosome)

    if len(schedule) != len(expected_matches):
        return False

    errors = validate_schedule(
        schedule,
        fixtures,
        verbose=False
    )

    return not errors


# ============================================================
# 3. KNOCKOUT REST REPAIR
# ============================================================

def repair_knockout_rest(chromosome, fixtures, valid_dates):
    """
    Ensures that a knockout match takes place after its
    dependent matches, respecting match duration and
    minimum rest days.
    """

    repaired = deepcopy(chromosome)

    required_rest = timedelta(
        days=MINIMUM_REST_DAYS
    )

    match_duration = timedelta(
        hours=MATCH_DURATION_HOURS
    )

    sorted_dates = sorted(valid_dates)

    time_slots = sorted(
        TIME_SLOTS,
        key=lambda time: datetime.strptime(
            time,
            "%H:%M"
        )
    )

    for _, fixture in fixtures.iterrows():

        match_id = str(fixture["match_id"])
        depends_on = fixture["depends_on"]

        if pd.isna(depends_on) or not str(depends_on).strip():
            continue

        dependencies = [
            dep.strip()
            for dep in str(depends_on).split(",")
        ]

        earliest_start = None

        for dependency in dependencies:

            if dependency not in repaired:
                raise ValueError(
                    f"Dependency {dependency} not found for {match_id}"
                )

            previous = repaired[dependency]

            previous_start = datetime.strptime(
                f"{previous['date']} {previous['time']}",
                "%Y-%m-%d %H:%M"
            )

            allowed_start = (
                previous_start
                + match_duration
                + required_rest
            )

            if (
                earliest_start is None
                or allowed_start > earliest_start
            ):
                earliest_start = allowed_start

        current = repaired[match_id]

        current_start = datetime.strptime(
            f"{current['date']} {current['time']}",
            "%Y-%m-%d %H:%M"
        )

        if current_start < earliest_start:

            found_slot = False

            for date in sorted_dates:

                for time in time_slots:

                    candidate = datetime.strptime(
                        f"{date} {time}",
                        "%Y-%m-%d %H:%M"
                    )

                    if candidate >= earliest_start:

                        current["date"] = date
                        current["time"] = time

                        found_slot = True
                        break

                if found_slot:
                    break

            if not found_slot:
                raise ValueError(
                    f"No valid rest-compliant slot found for {match_id}"
                )

    return repaired


# ============================================================
# 4. VENUE CONFLICT REPAIR
# ============================================================

def fix_venue_conflicts_keep_time(chromosome):
    """
    Resolves matches sharing the same date, time and venue.

    Only the venue is changed, so the date and time selected
    by the rest repair remain unchanged.
    """

    repaired = deepcopy(chromosome)

    used = {}

    for match_id in sorted(repaired):

        gene = repaired[match_id]

        key = (
            gene["date"],
            gene["time"]
        )

        taken = used.setdefault(key, set())

        if gene["venue"] in taken:

            free_venues = [
                venue
                for venue in VENUES
                if venue not in taken
            ]

            if free_venues:
                gene["venue"] = random.choice(
                    free_venues
                )

        taken.add(gene["venue"])

    return repaired


# ============================================================
# 5. SELECTION
# ============================================================

def tournament_selection(
    population,
    fitness_scores,
    tournament_size=3
):
    """
    Selects the best individual from a random tournament.
    """

    actual_size = min(
        tournament_size,
        len(population)
    )

    selected_indices = random.sample(
        range(len(population)),
        actual_size
    )

    winner_index = max(
        selected_indices,
        key=lambda index: fitness_scores[index]
    )

    return deepcopy(
        population[winner_index]
    )


def roulette_wheel_selection(population, fitness_scores):
    """
    Selects an individual with a probability proportional
    to its fitness.
    """

    total_fitness = sum(fitness_scores)

    if total_fitness <= 0:
        return tournament_selection(
            population,
            fitness_scores
        )

    selected = random.choices(
        population,
        weights=fitness_scores,
        k=1
    )[0]

    return deepcopy(selected)


# ============================================================
# 6. CROSSOVER
# ============================================================

def crossover(parent1, parent2):
    """
    Uniform crossover.

    For each match, the child inherits the complete gene
    from either parent with equal probability.
    """

    child = {}

    for match_id in parent1:

        if random.random() < 0.5:
            child[match_id] = deepcopy(
                parent1[match_id]
            )
        else:
            child[match_id] = deepcopy(
                parent2[match_id]
            )

    return child


# ============================================================
# 7. MUTATION AND REPAIR
# ============================================================

def mutation(
    chromosome,
    valid_dates,
    fixtures=None,
    mutation_rate=MUTATION_RATE,
    max_attempts=20
):
    """
    Applies mutation and repair.

    A mutated chromosome is returned only if it passes
    the project validator.

    If all attempts fail:
    - The original chromosome is returned if it is valid.
    - Otherwise, ValueError is raised.
    """

    if fixtures is None:
        fixtures = pd.read_csv(FIXTURES_PATH)

    original = deepcopy(chromosome)

    for attempt in range(max_attempts):

        mutated = deepcopy(original)

        # Apply mutation to individual genes.
        for match_id in mutated:

            if random.random() < mutation_rate:

                gene_type = random.choice(
                    ["time", "venue"]
                )

                if gene_type == "time":
                    mutated[match_id]["time"] = random.choice(
                        TIME_SLOTS
                    )

                else:
                    mutated[match_id]["venue"] = random.choice(
                        VENUES
                    )

        try:

            # Repair basic schedule conflicts and dependencies.
            mutated = repair_chromosome(
                mutated,
                valid_dates
            )

            # Repair knockout dependencies and rest.
            mutated = repair_knockout_rest(
                mutated,
                fixtures,
                valid_dates
            )

            # Resolve venue conflicts without changing repaired times.
            mutated = fix_venue_conflicts_keep_time(
                mutated
            )

            # Accept the chromosome only if it is valid.
            if is_valid_chromosome(mutated, fixtures):
                return mutated

        except (ValueError, KeyError, TypeError):
            # Try another mutation attempt.
            continue

    # If mutation attempts fail, preserve the original
    # only when it is already a valid chromosome.
    if is_valid_chromosome(original, fixtures):
        return original

    raise ValueError(
        "Mutation could not produce a valid chromosome."
    )


# ============================================================
# 8. ELITISM
# ============================================================

def elitism(
    population,
    fitness_scores,
    elitism_count=ELITISM_COUNT
):
    """
    Copies the best individuals unchanged into the next generation.
    """

    sorted_indices = sorted(
        range(len(population)),
        key=lambda index: fitness_scores[index],
        reverse=True
    )

    elite_count = min(
        elitism_count,
        len(population)
    )

    elite = [
        deepcopy(population[index])
        for index in sorted_indices[:elite_count]
    ]

    return elite


# ============================================================
# 9. MAIN GENETIC ALGORITHM
# ============================================================

def run_genetic_algorithm(
    population_size=POPULATION_SIZE,
    max_generations=MAX_GENERATIONS,
    crossover_rate=CROSSOVER_RATE,
    mutation_rate=MUTATION_RATE,
    elitism_count=None,
    tournament_size=3,
    selection="tournament",
    patience=30,
    target_fitness=None,
    seed=None,
    verbose=True,
    return_stats=False
):
    """
    Main Genetic Algorithm loop:

    1. Initialize population.
    2. Evaluate fitness.
    3. Select parents.
    4. Apply crossover.
    5. Apply mutation.
    6. Create the next generation.
    7. Repeat until a stopping condition is met.
    8. Return the best solution.
    """

    # --------------------------------------------------------
    # Check GA parameters
    # --------------------------------------------------------

    if population_size < 1:
        raise ValueError(
            "population_size must be at least 1."
        )

    if max_generations < 1:
        raise ValueError(
            "max_generations must be at least 1."
        )

    if tournament_size < 1:
        raise ValueError(
            "tournament_size must be at least 1."
        )

    if patience is not None and patience < 1:
        raise ValueError(
            "patience must be at least 1 or None."
        )

    if selection not in ("tournament", "roulette"):
        raise ValueError(
            "selection must be 'tournament' or 'roulette'."
        )

    if not 0 <= crossover_rate <= 1:
        raise ValueError(
            "crossover_rate must be between 0 and 1."
        )

    if not 0 <= mutation_rate <= 1:
        raise ValueError(
            "mutation_rate must be between 0 and 1."
        )

    # Use a seed for reproducible experiments.
    if seed is not None:
        random.seed(seed)

   # Use the configured elitism count.
    if elitism_count is None:
        elitism_count = ELITISM_COUNT

    if not isinstance(elitism_count, int) or not 0 <= elitism_count <= population_size:
        raise ValueError(
            "elitism_count must be between 0 and population_size."
        )
   
    # --------------------------------------------------------
    # Load project data
    # --------------------------------------------------------

    fixtures = pd.read_csv(FIXTURES_PATH)

    valid_dates = get_tournament_dates()

    # Cache previously calculated fitness values.
    fitness_cache = {}

    def fitness_of(chromosome):

        key = chromosome_key(chromosome)

        if key not in fitness_cache:

            fitness_cache[key] = evaluate_chromosome(
                chromosome,
                fixtures
            )

        return fitness_cache[key]

    # --------------------------------------------------------
    # Parent selection
    # --------------------------------------------------------

    def select_parent(pop, scores):

        if selection == "roulette":

            return roulette_wheel_selection(
                pop,
                scores
            )

        return tournament_selection(
            pop,
            scores,
            tournament_size
        )

    # --------------------------------------------------------
    # 1. Initial Population
    # --------------------------------------------------------

    population = generate_mixed_population(
        population_size,
        valid_dates
    )

    # Validate the initial population.
    for individual in population:

        if not is_valid_chromosome(
            individual,
            fixtures
        ):
            raise ValueError(
                "Initial population contains an invalid chromosome."
            )

    # Keep the baseline unchanged.
    # Apply mutation to the remaining individuals.
    for i in range(1, population_size):

        population[i] = mutation(
            population[i],
            valid_dates,
            fixtures,
            mutation_rate
        )

    best_chromosome = None
    best_fitness = -1

    fitness_history = []
    average_history = []

    generations_without_improvement = 0

    # ========================================================
    # 2. MAIN GA LOOP
    # ========================================================

    for generation in range(max_generations):

        # ----------------------------------------------------
        # Evaluate fitness
        # ----------------------------------------------------

        fitness_scores = [
            fitness_of(individual)
            for individual in population
        ]

        current_best_index = max(
            range(len(population)),
            key=lambda index: fitness_scores[index]
        )

        current_best_fitness = fitness_scores[
            current_best_index
        ]

        # ----------------------------------------------------
        # Track the best solution
        # ----------------------------------------------------

        if current_best_fitness > best_fitness:

            best_fitness = current_best_fitness

            best_chromosome = deepcopy(
                population[current_best_index]
            )

            generations_without_improvement = 0

        else:

            generations_without_improvement += 1

        # Save fitness history.
        fitness_history.append(best_fitness)

        average_history.append(
            sum(fitness_scores) / len(fitness_scores)
        )

        if verbose:

            print(
                f"Generation {generation + 1}: "
                f"Best Fitness = {best_fitness:.6f}"
            )

        # ----------------------------------------------------
        # Stopping conditions
        # ----------------------------------------------------

        if (
            target_fitness is not None
            and best_fitness >= target_fitness
        ):
            break

        if (
            patience is not None
            and generations_without_improvement >= patience
        ):
            break

        # ----------------------------------------------------
        # 3. Elitism
        # ----------------------------------------------------

        new_population = elitism(
            population,
            fitness_scores,
            elitism_count
        )

        # ----------------------------------------------------
        # 4. Selection, Crossover and Mutation
        # ----------------------------------------------------

        while len(new_population) < population_size:

            # Select two parents.
            parent1 = select_parent(
                population,
                fitness_scores
            )

            parent2 = select_parent(
                population,
                fitness_scores
            )

            # Apply crossover according to crossover rate.
            if random.random() < crossover_rate:

                child = crossover(
                    parent1,
                    parent2
                )

            else:

                child = deepcopy(parent1)

            # Apply mutation and validate the child.
            try:

                child = mutation(
                    child,
                    valid_dates,
                    fixtures,
                    mutation_rate
                )

            except ValueError:

                # Reject the invalid child.
                # Use an already valid individual instead.
                child = deepcopy(
                    random.choice(population)
                )

            # Add a valid individual to the new generation.
            new_population.append(child)

        # ----------------------------------------------------
        # 5. Replace the old population
        # ----------------------------------------------------

        population = new_population

    # ========================================================
    # 6. Return the best solution
    # ========================================================

    if best_chromosome is None:
        raise RuntimeError(
            "The Genetic Algorithm did not produce a solution."
        )

    if return_stats:

        return (
            best_chromosome,
            best_fitness,
            fitness_history,
            average_history
        )

    return (
        best_chromosome,
        best_fitness,
        fitness_history
    )


# ============================================================
# 10. SAVE GA RESULTS
# ============================================================

def save_ga_results(
    best_chromosome,
    best_fitness,
    fitness_history,
    average_history=None
):
    """
    Saves the best schedule and fitness history.
    """

    results_dir = PROJECT_ROOT / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_schedule = chromosome_to_dataframe(
        best_chromosome
    )

    best_schedule.to_csv(
        results_dir / "ga_best_schedule.csv",
        index=False
    )

    history = {
        "generation": range(
            1,
            len(fitness_history) + 1
        ),
        "best_fitness": fitness_history
    }

    if average_history is not None:

        history["average_fitness"] = average_history

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        results_dir / "ga_fitness_history.csv",
        index=False
    )

    print("\nGenetic Algorithm Results")

    print(
        f"Best Fitness: {best_fitness:.6f}"
    )

    print(
        f"Best schedule saved in: {results_dir}"
    )


# ============================================================
# 11. EXPERIMENTS
# ============================================================


def run_experiments(configs, runs=5):
    """
    Runs each GA configuration multiple times
    and records fitness and generation statistics.
    """

    rows = []

    for config in configs:

        scores = []
        generations = []

        for seed in range(runs):

            run_config = {
                **config,
                "seed": seed,
                "verbose": False,
                "return_stats": True
            }

            _, fitness, fitness_history, average_history = (
                run_genetic_algorithm(**run_config)
            )

            scores.append(fitness)
            generations.append(len(fitness_history))

        result = {
            **config,
            "mean_fitness": sum(scores) / len(scores),
            "best_fitness": max(scores),
            "worst_fitness": min(scores),
            "variance": (
                statistics.variance(scores)
                if len(scores) > 1 else 0.0
            ),
            "mean_generations": sum(generations) / len(generations)
        }

        rows.append(result)

        print(result)

    return pd.DataFrame(rows)

# ============================================================
# 12. MAIN
# ============================================================

if __name__ == "__main__":

    (
        best_chromosome,
        best_fitness,
        fitness_history,
        average_history
    ) = run_genetic_algorithm(
        return_stats=True
    )

    save_ga_results(
        best_chromosome,
        best_fitness,
        fitness_history,
        average_history
    )
