from src.genetic_algorithm import elitism


def test_elitism():

    population = [
        {"id": 1},
        {"id": 2},
        {"id": 3},
        {"id": 4},
        {"id": 5}
    ]

    fitness_scores = [
        0.001,
        0.005,
        0.003,
        0.009,
        0.002
    ]

    new_population = elitism(
        population,
        fitness_scores,
        elitism_count=2
    )

    assert len(new_population) == 2
    assert new_population[0]["id"] == 4
    assert new_population[1]["id"] == 2