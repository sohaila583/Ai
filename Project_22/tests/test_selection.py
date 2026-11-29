from src.genetic_algorithm import tournament_selection


def test_tournament_selection():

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

    selected = tournament_selection(
        population,
        fitness_scores,
        tournament_size=5
    )

    assert selected in population
    assert selected["id"] == 4