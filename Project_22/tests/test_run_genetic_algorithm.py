
from src.genetic_algorithm import run_genetic_algorithm


def test_run_genetic_algorithm():

    (
        best_chromosome,
        best_fitness,
        fitness_history,
        average_history
    ) = run_genetic_algorithm(
        population_size=4,
        max_generations=2,
        elitism_count=1,
        patience=None,
        seed=42,
        verbose=False,
        return_stats=True
    )

    # Check that the algorithm returns a solution.
    assert best_chromosome is not None
    assert isinstance(best_chromosome, dict)

    # Check that fitness is valid.
    assert isinstance(best_fitness, (int, float))
    assert best_fitness >= 0

    # Check fitness history.
    assert len(fitness_history) == 2
    assert len(average_history) == 2

    # Check that the best fitness is tracked.
    assert fitness_history[-1] == best_fitness
