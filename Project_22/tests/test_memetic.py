import random

import pytest

from src.genetic_algorithm import (
    default_problem, is_valid_chromosome, random_chromosome, run_genetic_algorithm,
)
from src.memetic_algorithm import (
    MOVES, NEIGHBORHOODS, Evaluator, LocalSearchStats, compare_ga_ma,
    generate_neighborhood, local_search, make_improve, random_neighbor,
    run_memetic_algorithm,
)

SMALL = dict(population_size=8, max_generations=4, patience=None,
             elitism_count=1, verbose=False)


def sample_schedule(seed=1):
    random.seed(seed)
    problem = default_problem()
    return problem, random_chromosome(problem)


def test_every_move_type_produces_neighbors():
    problem, chromosome = sample_schedule()
    found = {name for name, _ in generate_neighborhood(chromosome, problem, "all")}
    assert found == set(MOVES)


@pytest.mark.parametrize("moves", list(NEIGHBORHOODS))
def test_all_neighbors_are_valid_and_different(moves):
    problem, chromosome = sample_schedule(2)
    neighbors = generate_neighborhood(chromosome, problem, moves)
    assert neighbors
    for name, neighbor in neighbors:
        assert is_valid_chromosome(neighbor, problem=problem), name
        assert neighbor != chromosome, name


def test_neighborhood_does_not_modify_the_input():
    problem, chromosome = sample_schedule(3)
    before = {m: dict(g) for m, g in chromosome.items()}
    generate_neighborhood(chromosome, problem)
    random_neighbor(chromosome, problem)
    assert chromosome == before


def test_random_neighbor_is_valid():
    problem, chromosome = sample_schedule(4)
    random.seed(0)
    for _ in range(30):
        name, neighbor = random_neighbor(chromosome, problem, "all")
        assert name in MOVES
        assert is_valid_chromosome(neighbor, problem=problem)


def test_unknown_move_is_rejected():
    problem, chromosome = sample_schedule()
    with pytest.raises(ValueError):
        generate_neighborhood(chromosome, problem, "teleport")


@pytest.mark.parametrize("strategy", ["first", "best"])
def test_local_search_never_worsens_and_stays_valid(strategy):
    problem, chromosome = sample_schedule(5)
    before = problem.evaluate(chromosome)["total_penalty"]
    random.seed(1)
    improved = local_search(chromosome, problem, iterations=30, strategy=strategy)
    after = problem.evaluate(improved)
    assert after["valid"]
    assert after["total_penalty"] <= before


def test_local_search_improves_a_random_schedule():
    problem, chromosome = sample_schedule(6)
    before = problem.evaluate(chromosome)["total_penalty"]
    random.seed(2)
    improved = local_search(chromosome, problem, iterations=100, patience=100)
    assert problem.evaluate(improved)["total_penalty"] < before


def test_local_search_does_not_modify_the_input():
    problem, chromosome = sample_schedule(7)
    before = {m: dict(g) for m, g in chromosome.items()}
    local_search(chromosome, problem, iterations=20)
    assert chromosome == before


def test_zero_iterations_returns_the_same_schedule():
    problem, chromosome = sample_schedule(8)
    assert local_search(chromosome, problem, iterations=0) == chromosome


def test_invalid_strategy_is_rejected():
    problem, chromosome = sample_schedule()
    with pytest.raises(ValueError):
        local_search(chromosome, problem, strategy="random")


def test_rate_zero_never_runs_and_rate_one_always_runs():
    problem, chromosome = sample_schedule(9)
    improve, _, stats = make_improve(rate=0.0)
    assert improve(chromosome, problem) is chromosome
    assert (stats.calls, stats.applied) == (1, 0)

    improve, _, stats = make_improve(rate=1.0, iterations=5)
    improve(chromosome, problem)
    assert (stats.calls, stats.applied) == (1, 1)


def test_invalid_rate_is_rejected():
    with pytest.raises(ValueError):
        make_improve(rate=1.5)


def test_evaluator_counts_only_distinct_schedules():
    problem, chromosome = sample_schedule()
    evaluator = Evaluator(problem)
    evaluator(chromosome)
    evaluator(chromosome)
    assert evaluator.evaluations == 1


def test_memetic_algorithm_returns_a_valid_schedule():
    info = {}
    best, fitness, history, average = run_memetic_algorithm(
        seed=3, return_stats=True, info=info, local_search_iterations=5, **SMALL)
    assert is_valid_chromosome(best)
    assert len(history) == len(average) == 4
    assert history[-1] == fitness
    assert info["ls_calls"] > 0
    assert info["total_evaluations"] >= info["evaluations"]


def test_memetic_algorithm_is_reproducible():
    first = run_memetic_algorithm(seed=11, local_search_iterations=5, **SMALL)
    second = run_memetic_algorithm(seed=11, local_search_iterations=5, **SMALL)
    assert first[0] == second[0] and first[1] == second[1]


def test_memetic_with_rate_zero_matches_the_ga():
    ga = run_genetic_algorithm(seed=5, **SMALL)
    ma = run_memetic_algorithm(seed=5, local_search_rate=0.0, **SMALL)
    assert ga[1] == ma[1]
    assert ga[2] == ma[2]


def test_cannot_pass_improve_to_the_memetic_algorithm():
    with pytest.raises(ValueError):
        run_memetic_algorithm(improve=lambda c, p: c, **SMALL)


def test_compare_ga_ma_reports_both_algorithms():
    out = compare_ga_ma(seed=2, ga_options={k: v for k, v in SMALL.items()
                                            if k not in ("verbose",)},
                        ma_options={"local_search_iterations": 5})
    for key in ("ga", "ma"):
        assert out[key]["valid"]
        assert out[key]["info"]["total_evaluations"] > 0
    assert out["baseline"]["total_penalty"] > 0


def test_total_evaluations_counts_each_schedule_once(monkeypatch):
    seen, original = set(), type(default_problem()).evaluate

    def counting(self, chromosome):
        seen.add(tuple(sorted((m, tuple(g.values())) for m, g in chromosome.items())))
        return original(self, chromosome)

    monkeypatch.setattr(type(default_problem()), "evaluate", counting)
    info = {}
    run_memetic_algorithm(seed=4, info=info, population_size=30, max_generations=15,
                          patience=None, verbose=False)
    # a few overlaps with the initial population are not tracked
    assert abs(info["total_evaluations"] - len(seen)) <= 0.01 * len(seen)
