from src.genetic_algorithm import crossover
from src.representation import generate_baseline_chromosome


def test_crossover():

    parent1 = generate_baseline_chromosome()
    parent2 = generate_baseline_chromosome()

    child = crossover(parent1, parent2)

    assert child is not None
    assert isinstance(child, dict)
    assert len(child) == len(parent1)
    assert set(child.keys()) == set(parent1.keys())