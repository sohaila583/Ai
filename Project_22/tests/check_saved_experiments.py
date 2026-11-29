
import pandas as pd
from pathlib import Path

from src.validation import load_fixtures, validate_schedule
from src.evaluator import evaluate_schedule


EXPERIMENTS_DIR = Path("results/experiments")

experiment_files = {
    "Population 50": "ga_best_schedule_pop50.csv",
    "Population 100": "ga_best_schedule_pop100.csv",
    "Population 150": "ga_best_schedule_pop150.csv",
    "Mutation 0.05": "ga_best_schedule_mutation005.csv",
    "Mutation 0.2": "ga_best_schedule_mutation02.csv",
    "Tournament Selection": "ga_best_schedule_tournament.csv",
    "Roulette Selection": "ga_best_schedule_roulette.csv",
}


def check_experiments():

    fixtures = load_fixtures()

    results = []

    print("\n========== SAVED GA EXPERIMENTS ==========")

    for experiment_name, filename in experiment_files.items():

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

        result = {
            "Experiment": experiment_name,
            "Valid": len(errors) == 0,
            "Violations": len(errors),
            "Total Penalty": evaluation["total_penalty"],
            "Fitness": evaluation["fitness"],
        }

        results.append(result)

        print(f"\n{experiment_name}")
        print("Valid:", result["Valid"])
        print("Violations:", result["Violations"])
        print("Total Penalty:", result["Total Penalty"])
        print("Fitness:", result["Fitness"])

    if results:

        results_df = pd.DataFrame(results)

        output_path = EXPERIMENTS_DIR / "experiments_comparison.csv"

        results_df.to_csv(output_path, index=False)

        print("\n========== FINAL COMPARISON ==========")
        print(results_df.to_string(index=False))

        print("\nComparison saved to:", output_path)


if __name__ == "__main__":
    check_experiments()
