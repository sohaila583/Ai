
from pathlib import Path
from src.genetic_algorithm import run_experiments

configs = [
    {"population_size": 50},
    {"population_size": 100},
    {"population_size": 150},
    {"mutation_rate": 0.05},
    {"mutation_rate": 0.20},
    {"selection": "tournament"},
    {"selection": "roulette"},
]

results = run_experiments(configs, runs=5)

output_dir = Path("results/experiments")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "ga_experiments_new.csv"
results.to_csv(output_file, index=False)

print("\nExperiment results:")
print(results.to_string(index=False))
print(f"\nSaved to: {output_file}")
