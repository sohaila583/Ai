"""
GUI for the Genetic Algorithm and the Memetic Algorithm.
Run from the project folder:  python -m gui.app   then open http://127.0.0.1:5000
"""

import base64
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from flask import Flask, Response, render_template, request

import random

from src.genetic_algorithm import (CROSSOVER_METHODS, PATIENCE, TOURNAMENT_SIZE,
                                   run_genetic_algorithm, schedule_table)
from src.memetic_algorithm import (NEIGHBORHOODS, STRATEGIES, run_memetic_algorithm)
from src.problem import TournamentProblem, build_knockout_fixtures
from src.problem_config import (POPULATION_SIZE, MAX_GENERATIONS, CROSSOVER_RATE,
                                MUTATION_RATE, ELITISM_COUNT, LOCAL_SEARCH_RATE,
                                LOCAL_SEARCH_ITERATIONS)

ALGORITHMS = {"ga": "Genetic Algorithm (GA)", "ma": "Memetic Algorithm (MA)",
              "compare": "Compare GA and MA"}

app = Flask(__name__)
last_csv = {}


def default_form():
    p = TournamentProblem.default()
    teams = [t for f in p.fixtures if not f["depends_on"] for t in (f["team1"], f["team2"])]
    return {
        "teams": "\n".join(f"{t}, {p.preferred_venues.get(t, '')}" for t in teams),
        "venues": "\n".join(p.venues), "time_slots": ", ".join(p.time_slots),
        "start_date": p.start_date, "number_of_days": p.number_of_days,
        "min_rest_days": p.min_rest_days, "match_duration": p.match_duration_hours,
        "population_size": POPULATION_SIZE, "max_generations": MAX_GENERATIONS,
        "crossover_rate": CROSSOVER_RATE, "mutation_rate": MUTATION_RATE,
        "elitism_count": ELITISM_COUNT, "tournament_size": TOURNAMENT_SIZE,
        "patience": PATIENCE, "selection": "tournament",
        "crossover_method": "uniform", "seed": "42", "include_baseline": "on",
        "algorithm": "ga", "local_search_rate": LOCAL_SEARCH_RATE,
        "local_search_iterations": LOCAL_SEARCH_ITERATIONS,
        "neighborhood": "all", "strategy": "first", "runs": 5,
    }


def lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def number(form, key, kind, low, high):
    label = key.replace("_", " ")
    try:
        value = kind(form[key])
    except ValueError:
        raise ValueError(f"'{label}' must be a number.")
    if not low <= value <= high:
        raise ValueError(f"'{label}' must be between {low} and {high}.")
    return value


def problem_from_form(form):
    teams, preferred = [], {}
    for line in lines(form["teams"]):
        name, _, venue = (part.strip() for part in line.partition(","))
        if not name or name.startswith("Winner_"):
            raise ValueError(f"Invalid team line: {line}")
        teams.append(name)
        if venue:
            preferred[name] = venue
    settings = dict(
        fixtures=build_knockout_fixtures(teams), venues=lines(form["venues"]),
        time_slots=[s.strip() for s in form["time_slots"].split(",") if s.strip()],
        start_date=form["start_date"],
        number_of_days=number(form, "number_of_days", int, 1, 120),
        min_rest_days=number(form, "min_rest_days", int, 0, 30),
        match_duration_hours=number(form, "match_duration", float, 0.5, 12),
        preferred_venues=preferred,
    )
    problem = TournamentProblem(**settings)
    default = TournamentProblem.default()

    def signature(p):
        return ([(f["team1"], f["team2"]) for f in p.fixtures], p.venues, p.time_slots,
                p.dates, p.min_rest_days, p.match_duration_hours)

    # Unchanged inputs: use the project's own baseline schedule for comparison.
    problem.is_default = signature(problem) == signature(default)
    return problem


def convergence_plot(curves, baseline_penalty):
    """curves: list of (label, best_fitness_history, average_fitness_history)."""
    figure = Figure(figsize=(9, 3.8), dpi=120)
    axis = figure.subplots()
    for label, best, average in curves:
        x = range(1, len(best) + 1)
        line, = axis.plot(x, [1 / v - 1 for v in best], label=f"{label}: best penalty")
        axis.plot(x, [1 / v - 1 for v in average], alpha=0.5, color=line.get_color(),
                  ls=":", label=f"{label}: average (from mean fitness)")
    axis.axhline(baseline_penalty, ls="--", color="gray", label="Baseline")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Penalty (lower is better)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return base64.b64encode(buffer.getvalue()).decode()


def solve(form):
    algorithm = form.get("algorithm", "ga")
    if algorithm not in ALGORITHMS:
        raise ValueError("Unknown algorithm.")
    problem = problem_from_form(form)
    seed = form.get("seed", "").strip()
    population = number(form, "population_size", int, 2, 1000)
    seed_value = number(form, "seed", int, 0, 10**9) if seed else None
    if algorithm == "compare" and seed_value is None:
        seed_value = random.randrange(10**6)   # same start for GA and MA
    ga_settings = dict(
        population_size=population,
        max_generations=number(form, "max_generations", int, 1, 5000),
        crossover_rate=number(form, "crossover_rate", float, 0, 1),
        mutation_rate=number(form, "mutation_rate", float, 0, 1),
        elitism_count=number(form, "elitism_count", int, 0, population),
        tournament_size=number(form, "tournament_size", int, 1, population),
        patience=number(form, "patience", int, 1, 5000),
        selection=form["selection"], crossover_method=form["crossover_method"],
        include_baseline="include_baseline" in form, seed=seed_value,
        verbose=False, return_stats=True, problem=problem,
    )
    ma_settings = dict(
        local_search_rate=number(form, "local_search_rate", float, 0, 1),
        local_search_iterations=number(form, "local_search_iterations", int, 0, 1000),
        neighborhood=form.get("neighborhood", "all"),
        strategy=form.get("strategy", "first"),
    )
    if ma_settings["neighborhood"] not in NEIGHBORHOODS:
        raise ValueError("Unknown neighborhood.")
    if ma_settings["strategy"] not in STRATEGIES:
        raise ValueError("Unknown local-search strategy.")

    count = number(form, "runs", int, 1, 30) if algorithm == "compare" else 1
    # Run i of the GA and run i of the MA share a seed, so they start equally.
    seeds = [None if seed_value is None else seed_value + i for i in range(count)]
    functions = []
    if algorithm in ("ga", "compare"):
        functions.append(("GA", run_genetic_algorithm, {}))
    if algorithm in ("ma", "compare"):
        functions.append(("MA", run_memetic_algorithm, ma_settings))

    runs = []
    for name, function, extra in functions:
        repeats = []
        for seed in seeds:
            info = {}
            best, fitness, history, average = function(
                info=info, **extra, **{**ga_settings, "seed": seed})
            info.setdefault("total_evaluations", info.get("evaluations", 0))
            repeats.append((fitness, best, history, average, info))
        fitness, best, history, average, info = max(repeats, key=lambda r: r[0])
        penalties = [1 / r[0] - 1 for r in repeats]
        mean = lambda key: sum(r[4][key] for r in repeats) / count
        runs.append({
            "name": name, "best": best, "history": history, "average": average,
            "info": info, "penalties": penalties,
            "summary": {
                "mean_penalty": sum(penalties) / count,
                "worst_penalty": max(penalties),
                "runtime": mean("runtime_seconds"),
                "time_to_best": mean("time_to_best_seconds"),
                "generation": mean("best_generation"),
                "evaluations": mean("total_evaluations"),
            },
        })

    baseline_schedule = problem.baseline()
    baseline = problem.evaluate(baseline_schedule)
    for run in runs:
        run["result"] = problem.evaluate(run["best"])
        run["improvement"] = (100 * (1 - run["result"]["total_penalty"] / baseline["total_penalty"])
                              if baseline["total_penalty"] else 0.0)

    shown = [(run["name"], run["best"]) for run in runs]
    if algorithm == "compare":
        shown.insert(0, ("Baseline", baseline_schedule))
    last_csv.clear()
    schedules = []
    for name, chromosome in shown:
        table = schedule_table(chromosome, problem)
        last_csv[name.lower()] = table.to_csv(index=False)
        calendar = {}
        for row in table.to_dict("records"):
            calendar.setdefault(row["date"], {}).setdefault(row["time"], []).append(row)
        schedules.append({"name": name, "rows": table.to_dict("records"), "calendar": calendar})

    metrics = []
    for label, key in [("Hard violations", "hard_violation_count"),
                       ("Preferred venue penalty", "preferred_venue_penalty"),
                       ("Venue distribution penalty", "venue_distribution_penalty"),
                       ("Daily distribution penalty", "daily_distribution_penalty"),
                       ("Kick-off balance penalty", "kickoff_balance_penalty"),
                       ("Rest penalty", "rest_penalty"),
                       ("Total penalty", "total_penalty"), ("Fitness", "fitness")]:
        metrics.append((label, baseline[key], [r["result"][key] for r in runs]))

    efficiency, verdict = [], []
    if algorithm == "compare":
        rows = [("Mean penalty (quality, lower is better)", "mean_penalty", 2),
                ("Worst penalty", "worst_penalty", 2),
                ("Mean running time (s)", "runtime", 2),
                ("Mean time to reach the best (s)", "time_to_best", 2),
                ("Mean generation of the best", "generation", 1),
                ("Mean schedules evaluated", "evaluations", 0)]
        efficiency = [(label, ["%.*f" % (digits, r["summary"][key]) for r in runs])
                      for label, key, digits in rows]
        for label, key, unit in [("Solution quality", "mean_penalty", "mean penalty"),
                                 ("Speed", "time_to_best", "s to reach the best")]:
            ga, ma = (r["summary"][key] for r in runs)
            if abs(ga - ma) < 0.005:
                verdict.append(f"{label}: GA and MA are equal ({ga:.2f} {unit}).")
            else:
                winner = "GA" if ga < ma else "MA"
                verdict.append(f"{label}: {winner} is better (GA {ga:.2f}, MA {ma:.2f} {unit}).")

    names = [r["name"] for r in runs]
    return {
        "algorithm": algorithm, "names": names, "runs": runs,
        "title": "Baseline vs " + " vs ".join(names),
        "seed_used": seed_value, "count": count, "metrics": metrics,
        "efficiency": efficiency, "verdict": verdict, "schedules": schedules,
        "dates": problem.dates, "slots": sorted(problem.time_slots),
        "plot": convergence_plot([(r["name"], r["history"], r["average"]) for r in runs],
                                 baseline["total_penalty"]),
    }


PAGES = {
    "ga": ("Genetic Algorithm", "Run Genetic Algorithm"),
    "ma": ("Memetic Algorithm", "Run Memetic Algorithm"),
    "compare": ("Comparison: Baseline, GA, MA", "Compare the three"),
}


def show_page(algorithm):
    """One page per algorithm. The algorithm is fixed by the address, not by the form."""
    form, output, error = default_form(), None, None
    if request.method == "POST":
        form = {**default_form(), **request.form.to_dict()}
        form["algorithm"] = algorithm
        try:
            output = solve(form)
        except (ValueError, KeyError, RuntimeError) as problem_error:
            error = str(problem_error)
    form["algorithm"] = algorithm
    title, button = PAGES[algorithm]
    return render_template("index.html", form=form, out=output, error=error,
                           methods=CROSSOVER_METHODS, algorithm=algorithm,
                           pages=PAGES, page_title=title, button_text=button,
                           neighborhoods=list(NEIGHBORHOODS), strategies=STRATEGIES)


@app.route("/", methods=["GET", "POST"])
@app.route("/ga", methods=["GET", "POST"])
def ga_page():
    return show_page("ga")


@app.route("/ma", methods=["GET", "POST"])
def ma_page():
    return show_page("ma")


@app.route("/compare", methods=["GET", "POST"])
def compare_page():
    return show_page("compare")


@app.route("/schedule_<any(baseline, ga, ma):name>.csv")
def download(name):
    if name not in last_csv:
        return Response("Run the algorithm first.", status=404)
    return Response(last_csv[name].encode("utf-8-sig"), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}_schedule.csv"})


if __name__ == "__main__":
    app.run(debug=False)
