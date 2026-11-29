from copy import deepcopy

from src.genetic_algorithm import mutation
from src.representation import generate_baseline_chromosome
from src.schedule import get_tournament_dates


def test_mutation():

    chromosome = generate_baseline_chromosome()
    original = deepcopy(chromosome)

    valid_dates = get_tournament_dates()

    mutated = mutation(chromosome, valid_dates)

    assert mutated is not None
    assert isinstance(mutated, dict)
    assert set(mutated.keys()) == set(original.keys())