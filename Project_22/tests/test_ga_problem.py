import random

from src.genetic_algorithm import (default_problem, mutation, random_chromosome,
                                   run_genetic_algorithm, CROSSOVER_METHODS)
from src.problem import TournamentProblem, build_knockout_fixtures
from src.representation import chromosome_to_dataframe
from src.evaluator import evaluate_schedule
from src.validation import load_fixtures, validate_schedule


def test_fast_evaluator_matches_project_evaluator():
    problem, fixtures = default_problem(), load_fixtures()
    random.seed(7)
    for i in range(60):
        chromosome = random_chromosome(problem)
        if i % 2:  # also compare broken schedules
            for match_id in random.sample(problem.match_ids, 4):
                chromosome[match_id]["date"] = random.choice(problem.dates)
        frame = chromosome_to_dataframe(chromosome)
        old = evaluate_schedule(frame, fixtures, verbose=False)
        new = problem.evaluate(chromosome)
        assert len(new["errors"]) == len(validate_schedule(frame, fixtures, verbose=False))
        assert abs(old["total_penalty"] - new["total_penalty"]) < 1e-9


def test_mutation_changes_dates_and_stays_valid():
    problem = default_problem()
    random.seed(1)
    base = problem.baseline()
    results = [mutation(base, mutation_rate=0.5) for _ in range(50)]
    assert all(not problem.hard_violations(c) for c in results)
    assert any(c[m]["date"] != base[m]["date"] for c in results for m in base)


def test_ga_beats_baseline_with_every_crossover():
    problem = default_problem()
    start = problem.evaluate(problem.baseline())["fitness"]
    for method in CROSSOVER_METHODS:
        best, fitness, _ = run_genetic_algorithm(
            population_size=40, max_generations=40, seed=3,
            verbose=False, crossover_method=method)
        assert fitness > start
        assert not problem.hard_violations(best)


def test_user_defined_tournament():
    teams = [f"Team {i}" for i in range(8)]
    problem = TournamentProblem(
        build_knockout_fixtures(teams), ["North", "South"], ["14:00", "20:00"],
        "2027-01-01", 12, 2, 2, {"Team 0": "North"})
    best, _, _ = run_genetic_algorithm(
        population_size=30, max_generations=30, seed=0, verbose=False, problem=problem)
    assert len(best) == 7 and not problem.hard_violations(best)
