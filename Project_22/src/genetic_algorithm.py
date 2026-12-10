

import random
import time as clock
from bisect import bisect_left, bisect_right

import pandas as pd

from src.problem import TournamentProblem
from src.problem_config import (
    POPULATION_SIZE, MAX_GENERATIONS, CROSSOVER_RATE, MUTATION_RATE,
    ELITISM_COUNT, PROJECT_ROOT,
)

PATIENCE = 60
TOURNAMENT_SIZE = 3
CROSSOVER_METHODS = ("uniform", "one_point", "round")

_default_problem = None


def default_problem():
    global _default_problem
    if _default_problem is None:
        _default_problem = TournamentProblem.default()
    return _default_problem


def copy_chromosome(chromosome):
    return {match_id: dict(gene) for match_id, gene in chromosome.items()}


def _problem_with(fixtures, problem):
    """Uses the given problem, or the default one with the given fixtures."""
    if problem is not None:
        return problem
    problem = default_problem()
    if fixtures is None:
        return problem
    records = fixtures.fillna({"depends_on": ""}).to_dict("records")
    return TournamentProblem(**{
        **{k: getattr(problem, k) for k in TournamentProblem.__dataclass_fields__},
        "fixtures": records,
    })


# Fitness and validity

def evaluate_chromosome(chromosome, fixtures=None, problem=None):
    return _problem_with(fixtures, problem).evaluate(chromosome)["fitness"]


def chromosome_key(chromosome):
    return tuple((m, g["date"], g["time"], g["venue"])
                 for m, g in sorted(chromosome.items()))


def is_valid_chromosome(chromosome, fixtures=None, problem=None):
    return not _problem_with(fixtures, problem).hard_violations(chromosome)


# Repair and initial population

def repair(chromosome, problem, attempts=30):
    """
    Walks through the matches in bracket order. A gene is kept if it respects
    rest and venue availability; otherwise only that gene is rescheduled.
    The input is not modified.
    """
    hours = [problem.hour_of[s] for s in problem.starts]

    for _ in range(attempts):
        result, used, started, failed = {}, set(), {}, False

        for match_id in problem.match_ids:
            gene = chromosome.get(match_id) or {}
            earliest = max((started[d] + problem.gap_hours
                            for d in problem.dependencies[match_id]), default=0)
            latest = problem.latest[match_id]
            date, time, venue = gene.get("date"), gene.get("time"), gene.get("venue")
            hour = problem.hour_of.get((date, time))

            if hour is None or not earliest - 1e-9 <= hour <= latest:
                low = bisect_left(hours, earliest - 1e-9)
                high = bisect_right(hours, latest)
                if low >= high:
                    failed = True
                    break
                # Prefer to keep the date and only change the kick-off time.
                same_day = [s for s in problem.starts[low:high] if s[0] == date]
                date, time = random.choice(same_day or problem.starts[low:high])
                hour = problem.hour_of[(date, time)]

            if venue not in problem.venues or (date, time, venue) in used:
                free = [v for v in problem.venues if (date, time, v) not in used]
                if not free:
                    options = [(d, t, v) for d, t in problem.starts
                               if earliest - 1e-9 <= problem.hour_of[(d, t)] <= latest
                               for v in problem.venues if (d, t, v) not in used]
                    if not options:
                        failed = True
                        break
                    date, time, venue = random.choice(options)
                    hour = problem.hour_of[(date, time)]
                else:
                    venue = random.choice(free)

            used.add((date, time, venue))
            started[match_id] = hour
            result[match_id] = {"date": date, "time": time, "venue": venue}

        if not failed:
            return result
        chromosome = {}  # the genes block each other: rebuild from scratch

    raise ValueError("Could not build a valid schedule with these settings.")


def random_chromosome(problem):
    """A random schedule that satisfies all hard constraints."""
    raw, started = {}, {}
    hours = [problem.hour_of[s] for s in problem.starts]
    for match_id in problem.match_ids:
        earliest = max((started[d] + problem.gap_hours
                        for d in problem.dependencies[match_id]), default=0)
        low = bisect_left(hours, earliest - 1e-9)
        high = bisect_right(hours, problem.latest[match_id])
        # Bias towards earlier slots so that later rounds keep some freedom.
        index = int(random.triangular(low, max(low, high - 1) + 0.999, low))
        date, time = problem.starts[min(index, len(hours) - 1)]
        started[match_id] = problem.hour_of[(date, time)]
        raw[match_id] = {"date": date, "time": time,
                         "venue": random.choice(problem.venues)}
    return repair(raw, problem)


def initial_population(problem, size, include_baseline=True):
    population = [problem.baseline()] if include_baseline else []
    while len(population) < size:
        population.append(random_chromosome(problem))
    return population


# Selection

def tournament_selection(population, fitness_scores, tournament_size=TOURNAMENT_SIZE):
    """Best individual of a random sample."""
    sample = random.sample(range(len(population)), min(tournament_size, len(population)))
    winner = max(sample, key=lambda i: fitness_scores[i])
    return _copy_any(population[winner])


def roulette_wheel_selection(population, fitness_scores):
    """Probability proportional to fitness."""
    if sum(fitness_scores) <= 0:
        return _copy_any(random.choice(population))
    return _copy_any(random.choices(population, weights=fitness_scores, k=1)[0])


def _copy_any(individual):
    return {k: dict(v) if isinstance(v, dict) else v for k, v in individual.items()}


# Crossover

def crossover(parent1, parent2, method="uniform", problem=None):
    """
    uniform   : each match is taken from either parent with probability 0.5
    one_point : matches before a cut point (bracket order) come from parent1
    round     : each whole round is inherited from one parent
    The child may break constraints; mutation() / repair() fixes it.
    """
    ids = list(parent1)
    if method == "uniform":
        take_first = {m: random.random() < 0.5 for m in ids}
    elif method == "one_point":
        cut = random.randint(1, len(ids) - 1)
        take_first = {m: i < cut for i, m in enumerate(ids)}
    elif method == "round":
        problem = problem or default_problem()
        rounds = {str(f["match_id"]): f["round"] for f in problem.fixtures}
        choice = {r: random.random() < 0.5 for r in dict.fromkeys(rounds.values())}
        take_first = {m: choice[rounds[m]] for m in ids}
    else:
        raise ValueError(f"Unknown crossover method: {method}")
    return {m: dict(parent1[m] if take_first[m] else parent2[m]) for m in ids}


# Mutation

def _mutate_gene(mutated, match_id, problem):
    gene = mutated[match_id]
    kind = random.choices(
        ["date", "shift", "time", "venue", "preferred", "swap"],
        weights=[2, 2, 2, 2, 1, 1])[0]
    if kind == "date":                      # jump to any day
        gene["date"] = random.choice(problem.dates)
    elif kind == "shift":                   # move one or two days
        index = problem.dates.index(gene["date"]) + random.choice([-2, -1, 1, 2])
        gene["date"] = problem.dates[max(0, min(index, len(problem.dates) - 1))]
    elif kind == "time":
        gene["time"] = random.choice(problem.time_slots)
    elif kind == "venue":
        gene["venue"] = random.choice(problem.venues)
    elif kind == "preferred":               # move to a playing team's stadium
        fixture = problem.fixtures[problem.match_ids.index(match_id)]
        wanted = [problem.preferred_venues[t] for t in (fixture["team1"], fixture["team2"])
                  if t in problem.preferred_venues]
        gene["venue"] = random.choice(wanted or problem.venues)
    else:                                   # swap the venues of two matches
        other = mutated[random.choice(problem.match_ids)]
        gene["venue"], other["venue"] = other["venue"], gene["venue"]


def mutation(chromosome, valid_dates=None, fixtures=None,
             mutation_rate=MUTATION_RATE, max_attempts=20, problem=None):
    """
    Mutates each gene with probability mutation_rate, then repairs the result.
    The returned schedule always satisfies the hard constraints.
    (valid_dates is kept for compatibility; dates come from the problem.)
    """
    problem = _problem_with(fixtures, problem)
    mutated = copy_chromosome(chromosome)
    mutated = repair(mutated, problem)
    for match_id in problem.match_ids:
        if random.random() < mutation_rate:
            _mutate_gene(mutated, match_id, problem)
    return repair(mutated, problem, attempts=max_attempts)


# Elitism

def elitism(population, fitness_scores, elitism_count=ELITISM_COUNT):
    order = sorted(range(len(population)), key=lambda i: fitness_scores[i], reverse=True)
    return [_copy_any(population[i]) for i in order[:elitism_count]]


# Main loop

def run_genetic_algorithm(
    population_size=POPULATION_SIZE, max_generations=MAX_GENERATIONS,
    crossover_rate=CROSSOVER_RATE, mutation_rate=MUTATION_RATE,
    elitism_count=None, tournament_size=TOURNAMENT_SIZE,
    selection="tournament", patience=PATIENCE, target_fitness=None,
    seed=None, verbose=True, return_stats=False,
    problem=None, crossover_method="uniform", include_baseline=True,
    improve=None, info=None,
):
    """
    Returns (best_chromosome, best_fitness, fitness_history), plus
    average_history when return_stats=True.

    improve : optional function(chromosome, problem) -> chromosome applied to
              every child. This is the hook for the Memetic Algorithm.
    info    : optional dict that receives running time, evaluations and the
              generation in which the best solution was first found.
    """
    if population_size < 1:
        raise ValueError("population_size must be at least 1.")
    if max_generations < 1:
        raise ValueError("max_generations must be at least 1.")
    if tournament_size < 1:
        raise ValueError("tournament_size must be at least 1.")
    if patience is not None and patience < 1:
        raise ValueError("patience must be at least 1 or None.")
    if selection not in ("tournament", "roulette"):
        raise ValueError("selection must be 'tournament' or 'roulette'.")
    if crossover_method not in CROSSOVER_METHODS:
        raise ValueError(f"crossover_method must be one of {CROSSOVER_METHODS}.")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be between 0 and 1.")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")
    if elitism_count is None:
        elitism_count = min(ELITISM_COUNT, population_size)
    if not isinstance(elitism_count, int) or not 0 <= elitism_count <= population_size:
        raise ValueError("elitism_count must be between 0 and population_size.")

    if seed is not None:
        random.seed(seed)
    problem = problem or default_problem()
    started = clock.perf_counter()
    cache = {}

    def fitness_of(chromosome):
        key = chromosome_key(chromosome)
        if key not in cache:
            cache[key] = problem.evaluate(chromosome)["fitness"]
        return cache[key]

    def select(population, scores):
        if selection == "roulette":
            return roulette_wheel_selection(population, scores)
        return tournament_selection(population, scores, tournament_size)

    population = initial_population(problem, population_size, include_baseline)
    best, best_fitness = None, -1.0
    best_history, average_history = [], []
    stale, best_generation, time_to_best = 0, 0, 0.0

    for generation in range(1, max_generations + 1):
        scores = [fitness_of(c) for c in population]
        leader = max(range(len(population)), key=scores.__getitem__)

        if scores[leader] > best_fitness + 1e-12:
            best, best_fitness = copy_chromosome(population[leader]), scores[leader]
            best_generation, time_to_best = generation, clock.perf_counter() - started
            stale = 0
        else:
            stale += 1

        best_history.append(best_fitness)
        average_history.append(sum(scores) / len(scores))
        if verbose:
            print(f"Generation {generation}: best penalty = {1 / best_fitness - 1:.2f}, "
                  f"fitness = {best_fitness:.6f}")

        if target_fitness is not None and best_fitness >= target_fitness:
            break
        if patience is not None and stale >= patience:
            break
        if generation == max_generations:
            break

        children = elitism(population, scores, elitism_count)
        while len(children) < population_size:
            parent1 = select(population, scores)
            if random.random() < crossover_rate:
                child = crossover(parent1, select(population, scores),
                                  crossover_method, problem)
            else:
                child = parent1
            child = mutation(child, mutation_rate=mutation_rate, problem=problem)
            if improve is not None:
                child = improve(child, problem)
            children.append(child)
        population = children

    if info is not None:
        info.update(runtime_seconds=clock.perf_counter() - started,
                    time_to_best_seconds=time_to_best,
                    best_generation=best_generation,
                    generations=len(best_history), evaluations=len(cache))

    if return_stats:
        return best, best_fitness, best_history, average_history
    return best, best_fitness, best_history


# Output

def schedule_table(chromosome, problem=None):
    """Schedule with teams and rounds, sorted by kick-off."""
    problem = problem or default_problem()
    rows = [{"match_id": m, "round": f["round"], "team1": f["team1"],
             "team2": f["team2"], **chromosome[m]}
            for m, f in zip(problem.match_ids, problem.fixtures)]
    return pd.DataFrame(rows).sort_values(["date", "time", "venue"]).reset_index(drop=True)


def save_ga_results(best_chromosome, best_fitness, fitness_history,
                    average_history=None, results_dir=None):
    results_dir = results_dir or PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(default_problem().schedule_records(best_chromosome)).to_csv(
        results_dir / "ga_best_schedule.csv", index=False)
    history = {"generation": range(1, len(fitness_history) + 1),
               "best_fitness": fitness_history}
    if average_history is not None:
        history["average_fitness"] = average_history
    pd.DataFrame(history).to_csv(results_dir / "ga_fitness_history.csv", index=False)
    print(f"\nBest fitness: {best_fitness:.6f}\nSaved in: {results_dir}")


def run_experiments(configs, runs=5, problem=None, histories=None, schedules=None):
    """Runs every configuration with seeds 0..runs-1 and summarises the results."""
    problem = problem or default_problem()
    rows = []
    for config in configs:
        config = dict(config)
        name = config.pop("name", str(config))
        results = []
        for seed in range(runs):
            info = {}
            best, fitness, history = run_genetic_algorithm(
                **config, seed=seed, verbose=False, problem=problem, info=info)
            results.append((fitness, best, history, info))
        penalties = pd.Series([1 / r[0] - 1 for r in results])
        scores = pd.Series([r[0] for r in results])
        winner = max(results, key=lambda r: r[0])
        mean = lambda key: sum(r[3][key] for r in results) / runs
        rows.append({
            "experiment": name, "runs": runs,
            "valid_runs": sum(is_valid_chromosome(r[1], problem=problem) for r in results),
            "best_penalty": penalties.min(), "mean_penalty": penalties.mean(),
            "worst_penalty": penalties.max(),
            "std_penalty": penalties.std() if runs > 1 else 0.0,
            "mean_fitness": scores.mean(), "best_fitness": scores.max(),
            "mean_generations": mean("generations"),
            "mean_best_generation": mean("best_generation"),
            "mean_time_to_best_s": mean("time_to_best_seconds"),
            "mean_runtime_s": mean("runtime_seconds"),
        })
        if histories is not None:
            histories[name] = [r[2] for r in results]
        if schedules is not None:
            schedules[name] = winner[1]
        print(f"{name}: mean penalty {penalties.mean():.2f}, best {penalties.min():.2f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    info = {}
    best, fitness, history, average = run_genetic_algorithm(return_stats=True, info=info)
    save_ga_results(best, fitness, history, average)
    print(schedule_table(best).to_string(index=False))
    print(info)
