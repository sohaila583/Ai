"""
Experiments for the Memetic Algorithm (Person 5).

    python -m src.run_ma_experiments                # all experiments, 10 runs each
    python -m src.run_ma_experiments --runs 5       # faster
    python -m src.run_ma_experiments --budget 240   # stop after ~240 s (run again to continue)
    python -m src.run_ma_experiments --fresh        # ignore saved runs and start over

Every run (configuration + seed) is saved in results/experiments_ma/runs_cache.json,
so an interrupted or time-limited execution continues where it stopped.
Seeds are 0..runs-1, the same as the GA experiments, so GA and MA runs with the
same seed start from the same initial population (paired comparison).

Outputs (results/experiments_ma/):
    ma_experiments.csv         summary of every configuration
    ma_runs.csv                every single run
    convergence_*.png          best penalty per generation (mean of the runs)
    ga_vs_ma_summary.png       penalty, generation of best, evaluations: GA vs MA
    ma_best_schedule_*.csv     best schedule of each configuration
"""

import argparse
import json
import time as clock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.genetic_algorithm import default_problem, is_valid_chromosome, run_genetic_algorithm
from src.memetic_algorithm import run_memetic_algorithm
from src.problem_config import PROJECT_ROOT

OUTPUT = PROJECT_ROOT / "results" / "experiments_ma"
CACHE = OUTPUT / "runs_cache.json"
RUNS = 10
TOLERANCE = 1e-6

# (slug, label, kind, options)   kind: "ga" or "ma"
TIGHT = {"population_size": 20, "max_generations": 15, "patience": None,
         "include_baseline": False}
CONFIGS = {
    "ga": ("GA", "ga", {}),
    "ma": ("MA (rate 0.2, 20 steps, all moves)", "ma", {}),
    "rate01": ("MA rate 0.1", "ma", {"local_search_rate": 0.1}),
    "rate05": ("MA rate 0.5", "ma", {"local_search_rate": 0.5}),
    "rate10": ("MA rate 1.0", "ma", {"local_search_rate": 1.0}),
    "iter05": ("MA 5 steps", "ma", {"local_search_iterations": 5}),
    "iter50": ("MA 50 steps", "ma", {"local_search_iterations": 50}),
    "venue": ("MA venue moves only", "ma", {"neighborhood": "venue"}),
    "time": ("MA time moves only", "ma", {"neighborhood": "time"}),
    "best": ("MA best-of-5 strategy", "ma", {"strategy": "best"}),
    "ga_tight": ("GA (small budget)", "ga", TIGHT),
    "ma_tight": ("MA (small budget)", "ma", TIGHT),
    # GA given about as many evaluations as the small-budget MA
    "ga_equal": ("GA (pop 60, 20 generations)", "ga",
                 {**TIGHT, "population_size": 60, "max_generations": 20}),
}

# group -> slugs plotted together (the first one is the reference)
GROUPS = {
    "ga_vs_ma": ["ga", "ma"],
    "ls_rate": ["rate01", "ma", "rate05", "rate10"],
    "ls_iterations": ["iter05", "ma", "iter50"],
    "neighborhood": ["venue", "time", "ma"],
    "strategy": ["ma", "best"],
    "small_budget": ["ga_tight", "ma_tight", "ga_equal"],
}


def load_cache():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")


def run_once(slug, seed, problem):
    label, kind, options = CONFIGS[slug]
    info = {}
    common = dict(seed=seed, verbose=False, problem=problem, info=info, **options)
    if kind == "ga":
        best, fitness, history = run_genetic_algorithm(**common)
        info.update(ls_evaluations=0, total_evaluations=info["evaluations"],
                    ls_applied=0, ls_improved=0)
    else:
        best, fitness, history = run_memetic_algorithm(**common)
    return {
        "slug": slug, "seed": seed, "penalty": 1 / fitness - 1,
        "valid": is_valid_chromosome(best, problem=problem),
        "best_generation": info["best_generation"], "generations": info["generations"],
        "runtime_s": info["runtime_seconds"], "time_to_best_s": info["time_to_best_seconds"],
        "ga_evaluations": info["evaluations"], "ls_evaluations": info["ls_evaluations"],
        "total_evaluations": info["total_evaluations"],
        "ls_applied": info["ls_applied"], "ls_improved": info["ls_improved"],
        "history": [1 / v - 1 for v in history], "chromosome": best,
    }


def collect(runs, budget, fresh):
    """Runs the missing (configuration, seed) pairs, seed by seed."""
    problem = default_problem()
    cache = {} if fresh else load_cache()
    started = clock.perf_counter()
    for seed in range(runs):
        for slug in CONFIGS:
            key = f"{slug}|{seed}"
            if key in cache:
                continue
            if budget and clock.perf_counter() - started > budget:
                save_cache(cache)
                return cache, False
            cache[key] = run_once(slug, seed, problem)
            print(f"seed {seed:>2}  {slug:<9} penalty {cache[key]['penalty']:.3f}  "
                  f"{cache[key]['runtime_s']:.1f} s")
            save_cache(cache)
    return cache, True


def summarise(cache, runs, baseline_penalty):
    rows = []
    for slug, (label, kind, _) in CONFIGS.items():
        data = [cache[f"{slug}|{s}"] for s in range(runs) if f"{slug}|{s}" in cache]
        if not data:
            continue
        frame = pd.DataFrame(data)
        rows.append({
            "experiment": label, "slug": slug, "runs": len(data),
            "valid_runs": int(frame.valid.sum()),
            "best_penalty": frame.penalty.min(), "mean_penalty": frame.penalty.mean(),
            "worst_penalty": frame.penalty.max(),
            "std_penalty": frame.penalty.std() if len(data) > 1 else 0.0,
            "mean_generations": frame.generations.mean(),
            "mean_best_generation": frame.best_generation.mean(),
            "mean_time_to_best_s": frame.time_to_best_s.mean(),
            "mean_runtime_s": frame.runtime_s.mean(),
            "mean_ga_evaluations": frame.ga_evaluations.mean(),
            "mean_ls_evaluations": frame.ls_evaluations.mean(),
            "mean_total_evaluations": frame.total_evaluations.mean(),
            "baseline_penalty": baseline_penalty,
        })
    table = pd.DataFrame(rows)
    # runs that reach the best penalty found by ANY algorithm in the same budget class
    for slugs in (["ga", "ma", "rate01", "rate05", "rate10", "iter05", "iter50",
                   "venue", "time", "best"], ["ga_tight", "ma_tight", "ga_equal"]):
        part = table[table.slug.isin(slugs)]
        if part.empty:
            continue
        target = part.best_penalty.min()
        for index, slug in zip(part.index, part.slug):
            data = [cache[f"{slug}|{s}"]["penalty"] for s in range(runs)
                    if f"{slug}|{s}" in cache]
            table.loc[index, "runs_reaching_best"] = sum(p <= target + TOLERANCE for p in data)
            table.loc[index, "best_known_penalty"] = target
    return table


def convergence_plot(cache, slugs, runs, title, baseline_penalty, path):
    plt.figure(figsize=(8, 4.5))
    for slug in slugs:
        histories = [cache[f"{slug}|{s}"]["history"] for s in range(runs)
                     if f"{slug}|{s}" in cache]
        if not histories:
            continue
        length = max(map(len, histories))
        padded = [h + [h[-1]] * (length - len(h)) for h in histories]
        plt.plot(range(1, length + 1), [sum(col) / len(col) for col in zip(*padded)],
                 label=CONFIGS[slug][0])
    plt.axhline(baseline_penalty, ls="--", color="gray", label="Baseline")
    plt.xlabel("Generation")
    plt.ylabel(f"Best penalty (mean of {runs} runs)")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def summary_plot(table, path):
    part = table[table.slug.isin(["ga", "ma"])].set_index("slug")
    if len(part) < 2:
        return
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panels = [("mean_penalty", "std_penalty", "Final penalty (mean ± std)"),
              ("mean_best_generation", None, "Generation of the best (mean)"),
              ("mean_total_evaluations", None, "Schedules evaluated (mean)")]
    for axis, (column, error, title) in zip(axes, panels):
        values = [part.loc[s, column] for s in ("ga", "ma")]
        errors = [part.loc[s, error] for s in ("ga", "ma")] if error else None
        axis.bar(["GA", "MA"], values, yerr=errors, color=["#4c78a8", "#f58518"], capsize=4)
        axis.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Memetic Algorithm experiments")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--budget", type=float, default=None,
                        help="stop starting new runs after this many seconds")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    problem = default_problem()
    baseline_penalty = problem.evaluate(problem.baseline())["total_penalty"]

    cache, finished = collect(args.runs, args.budget, args.fresh)
    table = summarise(cache, args.runs, baseline_penalty)
    table.drop(columns=["slug"]).round(6).to_csv(OUTPUT / "ma_experiments.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("history", "chromosome")}
                  for r in cache.values()]).round(6).to_csv(OUTPUT / "ma_runs.csv", index=False)

    for group, slugs in GROUPS.items():
        convergence_plot(cache, slugs, args.runs, f"Convergence: {group.replace('_', ' ')}",
                         baseline_penalty, OUTPUT / f"convergence_{group}.png")
    summary_plot(table, OUTPUT / "ga_vs_ma_summary.png")

    for slug in CONFIGS:
        data = [cache[f"{slug}|{s}"] for s in range(args.runs) if f"{slug}|{s}" in cache]
        if data:
            winner = min(data, key=lambda r: r["penalty"])
            pd.DataFrame(problem.schedule_records(winner["chromosome"])).to_csv(
                OUTPUT / f"ma_best_schedule_{slug}.csv", index=False)

    show = ["experiment", "runs", "valid_runs", "best_penalty", "mean_penalty", "std_penalty",
            "mean_best_generation", "mean_runtime_s", "mean_total_evaluations",
            "runs_reaching_best"]
    print(table[show].round(3).to_string(index=False))
    if not finished:
        print("\nTime budget reached: run the command again to continue.")


if __name__ == "__main__":
    main()
