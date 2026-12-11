"""
GUI for the Genetic Algorithm and the Memetic Algorithm.
Run from the project folder:  python -m gui.app   then open http://127.0.0.1:5000
"""

import base64
import io
import random

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from flask import Flask, Response, render_template, request

from src.genetic_algorithm import (
    CROSSOVER_METHODS, PATIENCE, TOURNAMENT_SIZE,
    run_genetic_algorithm, schedule_table,
)
from src.memetic_algorithm import NEIGHBORHOODS, STRATEGIES, run_memetic_algorithm
from src.problem import TournamentProblem, build_knockout_fixtures
from src.problem_config import (
    POPULATION_SIZE, MAX_GENERATIONS, CROSSOVER_RATE,
    MUTATION_RATE, ELITISM_COUNT, LOCAL_SEARCH_RATE,
    LOCAL_SEARCH_ITERATIONS,
)

ALGORITHMS = {
    "ga": "Genetic Algorithm (GA)",
    "ma": "Memetic Algorithm (MA)",
    "compare": "Compare GA and MA",
}

app = Flask(__name__)
last_csv = {"text": ""}


def default_form():
    p = TournamentProblem.default()
    teams = [
        t for f in p.fixtures if not f["depends_on"]
        for t in (f["team1"], f["team2"])
    ]
    return {
        "teams": "\n".join(
            f"{t}, {p.preferred_venues.get(t, '')}" for t in teams
        ),
        "venues": "\n".join(p.venues),
        "time_slots": ", ".join(p.time_slots),
        "start_date": p.start_date,
        "number_of_days": p.number_of_days,
        "min_rest_days": p.min_rest_days,
        "match_duration": p.match_duration_hours,
        "population_size": POPULATION_SIZE,
        "max_generations": MAX_GENERATIONS,
        "crossover_rate": CROSSOVER_RATE,
        "mutation_rate": MUTATION_RATE,
        "elitism_count": ELITISM_COUNT,
        "tournament_size": TOURNAMENT_SIZE,
        "patience": PATIENCE,
        "selection": "tournament",
        "crossover_method": "uniform",
        "seed": "42",
        "include_baseline": "on",
        "algorithm": "ga",
        "local_search_rate": LOCAL_SEARCH_RATE,
        "local_search_iterations": LOCAL_SEARCH_ITERATIONS,
        "neighborhood": "all",
        "strategy": "first",
    }


def lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def number(form, key, kind, low, high):
    label = key.replace("_", " ")
    try:
        value = kind(form[key])
    except (ValueError, TypeError):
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
        fixtures=build_knockout_fixtures(teams),
        venues=lines(form["venues"]),
        time_slots=[
            s.strip() for s in form["time_slots"].split(",") if s.strip()
        ],
        start_date=form["start_date"],
        number_of_days=number(form, "number_of_days", int, 1, 120),
        min_rest_days=number(form, "min_rest_days", int, 0, 30),
        match_duration_hours=number(
            form, "match_duration", float, 0.5, 12
        ),
        preferred_venues=preferred,
    )
    problem = TournamentProblem(**settings)
    default = TournamentProblem.default()

    def signature(p):
        return (
            [(f["team1"], f["team2"]) for f in p.fixtures],
            p.venues, p.time_slots, p.dates,
            p.min_rest_days, p.match_duration_hours,
        )

    # Unchanged inputs: use the project's own baseline schedule for comparison.
    problem.is_default = signature(problem) == signature(default)
    return problem


# Replace the whole old `convergence_plot` function in gui/app.py with this block.
# (Nothing else in app.py changes: "plot": convergence_plot(...) stays as it is.)

THEMES = {
    "dark": {"bg": "#16210a", "fg": "#d9e3bd", "grid": "#3a4a1a",
             "base": "#bcc79e", "GA": "#ffd23f", "MA": "#c8ff00"},
    "light": {"bg": "#ffffff", "fg": "#2b3a12", "grid": "#d3dcb4",
              "base": "#5d6e3c", "GA": "#b88600", "MA": "#5c8a00"},
}


def draw_convergence(curves, baseline_penalty, theme):
    """curves: list of (label, best_fitness_history, average_fitness_history)."""
    c = THEMES[theme]
    figure = Figure(figsize=(9, 3.8), dpi=120, facecolor=c["bg"])
    axis = figure.subplots()
    axis.set_facecolor(c["bg"])
    for label, best, average in curves:
        color = c.get(label, c["MA"])
        x = range(1, len(best) + 1)
        axis.plot(
            x, [1 / v - 1 for v in best],
            color=color, lw=2.2, label=f"{label}: best penalty",
        )
        axis.plot(
            x, [1 / v - 1 for v in average],
            color=color, alpha=0.55, ls=":", lw=1.5,
            label=f"{label}: average (from mean fitness)",
        )
    axis.axhline(
        baseline_penalty, ls="--", color=c["base"], lw=1.4, label="Baseline"
    )
    axis.set_xlabel("Generation", color=c["fg"])
    axis.set_ylabel("Penalty (lower is better)", color=c["fg"])
    axis.tick_params(colors=c["fg"])
    axis.grid(color=c["grid"], lw=0.8)
    for spine in axis.spines.values():
        spine.set_color(c["grid"])
    axis.legend(
        fontsize=8, facecolor=c["bg"], edgecolor=c["grid"], labelcolor=c["fg"]
    )
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor=figure.get_facecolor())
    return base64.b64encode(buffer.getvalue()).decode()


def convergence_plot(curves, baseline_penalty):
    """Returns one PNG per site theme; the page shows the matching one."""
    return {
        theme: draw_convergence(curves, baseline_penalty, theme)
        for theme in THEMES
    }


def solve(form):
    algorithm = form.get("algorithm", "ga")
    if algorithm not in ALGORITHMS:
        raise ValueError("Unknown algorithm.")

    problem = problem_from_form(form)
    seed = form.get("seed", "").strip()
    population = number(form, "population_size", int, 2, 1000)
    seed_value = number(form, "seed", int, 0, 10**9) if seed else None
    if algorithm == "compare" and seed_value is None:
        seed_value = random.randrange(10**6)  # same start for GA and MA

    ga_settings = dict(
        population_size=population,
        max_generations=number(form, "max_generations", int, 1, 5000),
        crossover_rate=number(form, "crossover_rate", float, 0, 1),
        mutation_rate=number(form, "mutation_rate", float, 0, 1),
        elitism_count=number(form, "elitism_count", int, 0, population),
        tournament_size=number(form, "tournament_size", int, 1, population),
        patience=number(form, "patience", int, 1, 5000),
        selection=form["selection"],
        crossover_method=form["crossover_method"],
        include_baseline="include_baseline" in form,
        seed=seed_value,
        verbose=False,
        return_stats=True,
        problem=problem,
    )

    ma_settings = dict(
        local_search_rate=number(form, "local_search_rate", float, 0, 1),
        local_search_iterations=number(
            form, "local_search_iterations", int, 0, 1000
        ),
        neighborhood=form.get("neighborhood", "all"),
        strategy=form.get("strategy", "first"),

        # Enable the two new search options for every MA run.
        # These arguments require the updated src/memetic_algorithm.py.
        guidance="penalty",
        adaptive_search=True,
    )

    if ma_settings["neighborhood"] not in NEIGHBORHOODS:
        raise ValueError("Unknown neighborhood.")
    if ma_settings["strategy"] not in STRATEGIES:
        raise ValueError("Unknown local-search strategy.")

    runs = []
    if algorithm in ("ga", "compare"):
        info = {}
        best, fitness, history, average = run_genetic_algorithm(
            info=info, **ga_settings
        )
        runs.append({
            "name": "GA", "best": best, "history": history,
            "average": average, "info": info,
        })

    if algorithm in ("ma", "compare"):
        info = {}
        best, fitness, history, average = run_memetic_algorithm(
            info=info, **ma_settings, **ga_settings
        )
        runs.append({
            "name": "MA", "best": best, "history": history,
            "average": average, "info": info,
        })

    baseline = problem.evaluate(problem.baseline())
    for run in runs:
        run["result"] = problem.evaluate(run["best"])
        run["info"].setdefault(
            "total_evaluations", run["info"].get("evaluations", 0)
        )
        run["improvement"] = (
            100 * (
                1 - run["result"]["total_penalty"]
                / baseline["total_penalty"]
            )
            if baseline["total_penalty"] else 0.0
        )

    shown = runs[-1]  # MA if it ran, otherwise GA
    table = schedule_table(shown["best"], problem)
    last_csv["text"] = table.to_csv(index=False)

    calendar = {}
    for row in table.to_dict("records"):
        calendar.setdefault(row["date"], {}).setdefault(
            row["time"], []
        ).append(row)

    metrics = []
    for label, key in [
        ("Hard violations", "hard_violation_count"),
        ("Preferred venue penalty", "preferred_venue_penalty"),
        ("Venue distribution penalty", "venue_distribution_penalty"),
        ("Daily distribution penalty", "daily_distribution_penalty"),
        ("Kick-off balance penalty", "kickoff_balance_penalty"),
        ("Rest penalty", "rest_penalty"),
        ("Total penalty", "total_penalty"),
        ("Fitness", "fitness"),
    ]:
        metrics.append(
            (label, baseline[key], [r["result"][key] for r in runs])
        )

    names = [r["name"] for r in runs]
    return {
        "algorithm": algorithm,
        "names": names,
        "runs": runs,
        "shown": shown,
        "title": "Baseline vs " + " vs ".join(names),
        "seed_used": seed_value,
        "metrics": metrics,
        "baseline": baseline,
        "rows": table.to_dict("records"),
        "calendar": calendar,
        "dates": problem.dates,
        "slots": sorted(problem.time_slots),
        "plot": convergence_plot(
            [(r["name"], r["history"], r["average"]) for r in runs],
            baseline["total_penalty"],
        ),
    }


PAGES = {
    "ga": ("Genetic Algorithm", "Run Genetic Algorithm"),
    "ma": ("Memetic Algorithm", "Run Memetic Algorithm"),
    "compare": ("GA vs MA comparison", "Run GA and MA"),
}


def show_page(algorithm):
    """One page per algorithm. The algorithm is fixed by the address, not by the form."""
    form, output, error = default_form(), None, None
    if request.method == "POST":
        form = {**default_form(), **request.form.to_dict()}
        form["algorithm"] = algorithm
        try:
            output = solve(form)
        except (ValueError, KeyError, RuntimeError, TypeError) as problem_error:
            error = str(problem_error)

    form["algorithm"] = algorithm
    title, button = PAGES[algorithm]
    return render_template(
        "index.html",
        form=form,
        out=output,
        error=error,
        methods=CROSSOVER_METHODS,
        algorithm=algorithm,
        pages=PAGES,
        page_title=title,
        button_text=button,
        neighborhoods=list(NEIGHBORHOODS),
        strategies=STRATEGIES,
    )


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


@app.route("/schedule.csv")
def download():
    return Response(
        last_csv["text"].encode("utf-8-sig"),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=schedule.csv"
        },
    )


if __name__ == "__main__":
    app.run(debug=False)
