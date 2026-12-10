import pandas as pd
from pathlib import Path

from src.validation import load_fixtures, validate_schedule
from src.evaluator import evaluate_schedule


EXPERIMENTS_DIR = Path("results/experiments")

EXPERIMENT_FILES = {
    "Population 50": "ga_best_schedule_pop50.csv",
    "Population 100": "ga_best_schedule_pop100.csv",
    "Population 150": "ga_best_schedule_pop150.csv",
    "Mutation 0.05": "ga_best_schedule_mutation005.csv",
    "Mutation 0.20": "ga_best_schedule_mutation02.csv",
    "Roulette Selection": "ga_best_schedule_roulette.csv",
    "Tournament Selection": "ga_best_schedule_tournament.csv",
}


def test_experiments():

    fixtures = load_fixtures()
    results = []

    print("\nGa experiments validation")

    for experiment_name, filename in EXPERIMENT_FILES.items():

        file_path = EXPERIMENTS_DIR / filename

        if not file_path.exists():
            print(f"\n{experiment_name}: FILE NOT FOUND")
            continue

        schedule = pd.read_csv(file_path)

        errors = validate_schedule(
            schedule,
            fixtures,
            verbose=False
        )

        evaluation = evaluate_schedule(
            schedule,
            fixtures,
            verbose=False
        )

        results.append({
            "Experiment": experiment_name,
            "Valid": len(errors) == 0,
            "Violations": len(errors),
            "Fitness": evaluation["fitness"],
            "Total Penalty": evaluation["total_penalty"],
            "Soft Penalty": evaluation["soft_penalty"],
        })

        status = "PASSED" if not errors else "FAILED"

        print(f"\n{experiment_name}: {status}")
        print("Violations:", len(errors))
        print("Fitness:", evaluation["fitness"])
        print("Total Penalty:", evaluation["total_penalty"])

    assert len(results) == len(EXPERIMENT_FILES), "Run: python -m src.run_ga_experiments"
    assert all(r["Valid"] for r in results)

    if results:

        results_df = pd.DataFrame(results)

        output_path = EXPERIMENTS_DIR / "experiments_comparison.csv"
        results_df.to_csv(output_path, index=False)

        print("\nComparison")
        print(results_df.to_string(index=False))
        print("\nComparison saved to:", output_path)


if __name__ == "__main__":
    test_experiments()
