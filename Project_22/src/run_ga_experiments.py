"""Parameter study for the GA. Run:  python -m src.run_ga_experiments"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.genetic_algorithm import default_problem, run_experiments
from src.problem_config import PROJECT_ROOT

OUTPUT = PROJECT_ROOT / "results" / "experiments"
RUNS = 10

# The first configuration is the reference; each other one changes one parameter.
GROUPS = {
    "population": [("Population 50", "pop50", {"population_size": 50}),
                   ("Population 100", "pop100", {}),
                   ("Population 150", "pop150", {"population_size": 150})],
    "mutation": [("Mutation 0.02", "mutation002", {"mutation_rate": 0.02}),
                 ("Mutation 0.05", "mutation005", {"mutation_rate": 0.05}),
                 ("Mutation 0.10", "pop100", {}),
                 ("Mutation 0.20", "mutation02", {"mutation_rate": 0.20})],
    "selection": [("Tournament Selection", "tournament", {}),
                  ("Roulette Selection", "roulette", {"selection": "roulette"})],
    "crossover": [("Uniform crossover", "uniform", {}),
                  ("One-point crossover", "one_point", {"crossover_method": "one_point"}),
                  ("Round crossover", "round", {"crossover_method": "round"}),
                  ("Crossover rate 0.6", "crossover06", {"crossover_rate": 0.6}),
                  ("Crossover rate 0.95", "crossover095", {"crossover_rate": 0.95})],
    "elitism": [("Elitism 0", "elite0", {"elitism_count": 0}),
                ("Elitism 2", "elite2", {}),
                ("Elitism 10", "elite10", {"elitism_count": 10})],
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    problem = default_problem()
    baseline = problem.evaluate(problem.baseline())

    unique = {}
    for items in GROUPS.values():
        for name, _, config in items:
            unique.setdefault(tuple(sorted(config.items())), (name, config))
    histories, schedules = {}, {}
    table = run_experiments([{"name": n, **c} for n, c in unique.values()],
                            runs=RUNS, histories=histories, schedules=schedules)

    rows = []
    for group, items in GROUPS.items():
        for name, slug, config in items:
            source = unique[tuple(sorted(config.items()))][0]
            row = table[table.experiment == source].iloc[0].to_dict()
            rows.append({"group": group, **row, "experiment": name})
            pd.DataFrame(problem.schedule_records(schedules[source])).to_csv(
                OUTPUT / f"ga_best_schedule_{slug}.csv", index=False)

        plt.figure(figsize=(8, 4.5))
        for name, _, config in items:
            runs = histories[unique[tuple(sorted(config.items()))][0]]
            length = max(map(len, runs))
            padded = [h + [h[-1]] * (length - len(h)) for h in runs]
            plt.plot(range(1, length + 1),
                     [sum(1 / v - 1 for v in col) / len(col) for col in zip(*padded)],
                     label=name)
        plt.axhline(baseline["total_penalty"], ls="--", color="gray", label="Baseline")
        plt.xlabel("Generation")
        plt.ylabel(f"Best penalty (mean of {RUNS} runs)")
        plt.title(f"GA convergence: {group}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT / f"convergence_{group}.png", dpi=150)
        plt.close()

    result = pd.DataFrame(rows).round(6)
    result["baseline_penalty"] = baseline["total_penalty"]
    result.to_csv(OUTPUT / "ga_experiments.csv", index=False)
    print(result[["group", "experiment", "valid_runs", "best_penalty", "mean_penalty",
                  "std_penalty", "mean_best_generation", "mean_runtime_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
