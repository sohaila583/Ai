import random
import time as clock
from dataclasses import dataclass

import pandas as pd

from src.genetic_algorithm import (
    chromosome_key, copy_chromosome, default_problem, is_valid_chromosome,
    run_genetic_algorithm, schedule_table,
)
from src.problem_config import (
    LOCAL_SEARCH_ITERATIONS, LOCAL_SEARCH_RATE, PROJECT_ROOT,
)

MOVES = ("venue", "preferred", "venue_swap", "time", "day", "slot_swap")
NEIGHBORHOODS = {
    "venue": ("venue", "preferred", "venue_swap"),
    "time": ("time", "day", "slot_swap"),
    "all": MOVES,
}
STRATEGIES = ("first", "best")
NEIGHBORS_PER_STEP = 5
LOCAL_SEARCH_PATIENCE = 8
EPSILON = 1e-9


class Evaluator:

    def __init__(self, problem, cache_limit=200_000):
        self.problem = problem
        self.cache = {}
        self.cache_limit = cache_limit
        self.evaluations = 0

    def __call__(self, chromosome):
        key = chromosome_key(chromosome)
        hit = self.cache.get(key)
        if hit is None:
            self.evaluations += 1
            result = self.problem.evaluate(chromosome)
            hit = (result["total_penalty"], result["valid"])
            if len(self.cache) < self.cache_limit:
                self.cache[key] = hit
        return hit


@dataclass
class LocalSearchStats:
    calls: int = 0
    applied: int = 0
    improved: int = 0
    steps: int = 0
    total_gain: float = 0.0
    history: list = None
    move_attempts: dict = None
    move_improvements: dict = None

    def __post_init__(self):
        self.history = [] if self.history is None else self.history
        self.move_attempts = {name: 0 for name in MOVES} if self.move_attempts is None else self.move_attempts
        self.move_improvements = {name: 0 for name in MOVES} if self.move_improvements is None else self.move_improvements


class _Context:

    def __init__(self, chromosome, problem):
        self.p = problem
        self.chrom = chromosome
        self.owner = {(g["date"], g["time"], g["venue"]): m
                      for m, g in chromosome.items()}
        self.hour = {m: problem.hour_of[(g["date"], g["time"])]
                     for m, g in chromosome.items()}
        dependants = getattr(problem, "_ma_dependants", None)
        if dependants is None:
            dependants = {m: [] for m in problem.match_ids}
            for m, deps in problem.dependencies.items():
                for d in deps:
                    dependants[d].append(m)
            problem._ma_dependants = dependants
        self.dependants = dependants

    def free(self, slot, allowed=()):
        owner = self.owner.get(slot)
        return owner is None or owner in allowed

    def start_ok(self, match_id, hour, overrides=None):
        p = self.p
        if hour > p.latest[match_id] + EPSILON:
            return False
        get = (lambda x: overrides.get(x, self.hour[x])) if overrides else self.hour.get
        for dep in p.dependencies[match_id]:
            if hour - get(dep) < p.gap_hours - EPSILON:
                return False
        for nxt in self.dependants[match_id]:
            if get(nxt) - hour < p.gap_hours - EPSILON:
                return False
        return True


def _venue_edits(ctx):
    for m in ctx.p.match_ids:
        g = ctx.chrom[m]
        for venue in ctx.p.venues:
            if venue != g["venue"] and ctx.free((g["date"], g["time"], venue)):
                yield {m: (g["date"], g["time"], venue)}


def _preferred_edits(ctx):
    p = ctx.p
    for m, fixture in zip(p.match_ids, p.fixtures):
        g = ctx.chrom[m]
        for team in (fixture["team1"], fixture["team2"]):
            venue = p.preferred_venues.get(team)
            if venue and venue != g["venue"] and ctx.free((g["date"], g["time"], venue)):
                yield {m: (g["date"], g["time"], venue)}


def _venue_swap_edits(ctx):
    ids = ctx.p.match_ids
    for i, a in enumerate(ids):
        ga = ctx.chrom[a]
        for b in ids[i + 1:]:
            gb = ctx.chrom[b]
            if ga["venue"] == gb["venue"]:
                continue
            slot_a = (ga["date"], ga["time"], gb["venue"])
            slot_b = (gb["date"], gb["time"], ga["venue"])
            if ctx.free(slot_a, (b,)) and ctx.free(slot_b, (a,)):
                yield {a: slot_a, b: slot_b}


def _time_edits(ctx):
    p = ctx.p
    for m in p.match_ids:
        g = ctx.chrom[m]
        for time in p.time_slots:
            if time == g["time"]:
                continue
            if (ctx.free((g["date"], time, g["venue"]))
                    and ctx.start_ok(m, p.hour_of[(g["date"], time)])):
                yield {m: (g["date"], time, g["venue"])}


def _day_edits(ctx):
    p = ctx.p
    for m in p.match_ids:
        g = ctx.chrom[m]
        index = p.dates.index(g["date"])
        for delta in (-2, -1, 1, 2):
            if not 0 <= index + delta < len(p.dates):
                continue
            date = p.dates[index + delta]
            if (ctx.free((date, g["time"], g["venue"]))
                    and ctx.start_ok(m, p.hour_of[(date, g["time"])])):
                yield {m: (date, g["time"], g["venue"])}


def _slot_swap_edits(ctx):
    p = ctx.p
    ids = p.match_ids
    for i, a in enumerate(ids):
        ga = ctx.chrom[a]
        for b in ids[i + 1:]:
            gb = ctx.chrom[b]
            if (ga["date"], ga["time"]) == (gb["date"], gb["time"]):
                continue
            slot_a = (gb["date"], gb["time"], ga["venue"])
            slot_b = (ga["date"], ga["time"], gb["venue"])
            if not (ctx.free(slot_a, (b,)) and ctx.free(slot_b, (a,))):
                continue
            if (ctx.start_ok(a, ctx.hour[b], {b: ctx.hour[a]})
                    and ctx.start_ok(b, ctx.hour[a], {a: ctx.hour[b]})):
                yield {a: slot_a, b: slot_b}


_GENERATORS = {
    "venue": _venue_edits, "preferred": _preferred_edits,
    "venue_swap": _venue_swap_edits, "time": _time_edits,
    "day": _day_edits, "slot_swap": _slot_swap_edits,
}


def _move_names(moves):
    names = NEIGHBORHOODS[moves] if isinstance(moves, str) and moves in NEIGHBORHOODS \
        else ((moves,) if isinstance(moves, str) else tuple(moves))
    unknown = [n for n in names if n not in _GENERATORS]
    if unknown:
        raise ValueError(f"Unknown move(s) {unknown}. Use {MOVES} or one of {tuple(NEIGHBORHOODS)}.")
    return names


def _apply(chromosome, edit):
    child = copy_chromosome(chromosome)
    for match_id, (date, time, venue) in edit.items():
        child[match_id] = {"date": date, "time": time, "venue": venue}
    return child


def generate_neighborhood(chromosome, problem, moves="all"):
    ctx = _Context(chromosome, problem)
    return [(name, _apply(chromosome, edit))
            for name in _move_names(moves) for edit in _GENERATORS[name](ctx)]


def random_neighbor(chromosome, problem, moves="all", rng=random, _ctx=None):
    ctx = _ctx or _Context(chromosome, problem)
    names = list(_move_names(moves))
    rng.shuffle(names)
    for name in names:
        edits = list(_GENERATORS[name](ctx))
        if edits:
            return name, _apply(chromosome, rng.choice(edits))
    return None


_PENALTY_COMPONENTS = (
    "preferred_venue_penalty", "venue_distribution_penalty",
    "daily_distribution_penalty", "kickoff_balance_penalty", "rest_penalty",
)


def _dominant_penalty(evaluation):
    return max(_PENALTY_COMPONENTS, key=lambda key: evaluation.get(key, 0.0))


def _weighted_random_neighbor(chromosome, problem, moves, weights, rng, ctx):
    names = list(_move_names(moves))
    rng.shuffle(names)
    available = []
    for name in names:
        edits = list(_GENERATORS[name](ctx))
        if edits:
            available.append((name, edits, max(0.01, weights.get(name, 1.0))))
    if not available:
        return None
    total = sum(item[2] for item in available)
    pick = rng.random() * total
    for name, edits, weight in available:
        pick -= weight
        if pick <= 0:
            return name, _apply(chromosome, rng.choice(edits))
    name, edits, _ = available[-1]
    return name, _apply(chromosome, rng.choice(edits))


def _guided_candidate_key(candidate_eval, dominant_key):
    return (candidate_eval.get(dominant_key, 0.0), candidate_eval["total_penalty"])


def local_search(chromosome, problem, iterations=LOCAL_SEARCH_ITERATIONS,
                 moves="all", strategy="first", neighbors_per_step=NEIGHBORS_PER_STEP,
                 patience=LOCAL_SEARCH_PATIENCE, evaluator=None, stats=None, rng=random,
                 guidance="random", adaptive=False):
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}.")
    if guidance not in ("random", "penalty"):
        raise ValueError("guidance must be 'random' or 'penalty'.")
    if iterations < 0:
        raise ValueError("iterations cannot be negative.")
    evaluator = evaluator or Evaluator(problem)

    current = copy_chromosome(chromosome)
    penalty, valid = evaluator(current)
    current_eval = problem.evaluate(current)
    start_penalty = penalty
    sample = 1 if strategy == "first" else max(1, neighbors_per_step)
    stale, steps = 0, 0
    move_weights = {name: 1.0 for name in _move_names(moves)}

    for _ in range(iterations):
        steps += 1
        ctx = _Context(current, problem)
        best_neighbor, best_penalty, best_move = None, penalty, None
        dominant_key = _dominant_penalty(current_eval)
        best_guided_key = (current_eval.get(dominant_key, 0.0), penalty)
        for _ in range(sample):
            found = (_weighted_random_neighbor(current, problem, moves, move_weights, rng, ctx)
                     if adaptive else random_neighbor(current, problem, moves, rng, _ctx=ctx))
            if found is None:
                break
            move_name, candidate = found
            if stats is not None:
                stats.move_attempts[move_name] = stats.move_attempts.get(move_name, 0) + 1
            cand_penalty, cand_valid = evaluator(candidate)
            if not cand_valid:
                continue
            cand_eval = problem.evaluate(candidate) if guidance == "penalty" else None
            improves = cand_penalty < best_penalty - EPSILON
            guided_key = _guided_candidate_key(cand_eval, dominant_key) if cand_eval else (cand_penalty,)
            if improves and (best_neighbor is None or
                             (guidance == "penalty" and guided_key < best_guided_key) or
                             (guidance == "random" and cand_penalty < best_penalty - EPSILON)):
                best_neighbor, best_penalty, best_move = candidate, cand_penalty, move_name
                if cand_eval is not None:
                    best_guided_key = guided_key
        if best_neighbor is not None:
            current, penalty, stale = best_neighbor, best_penalty, 0
            current_eval = problem.evaluate(current)
            if stats is not None and best_move is not None:
                stats.move_improvements[best_move] = stats.move_improvements.get(best_move, 0) + 1
            if adaptive and best_move is not None:
                move_weights[best_move] = min(8.0, move_weights[best_move] * 1.25)
        else:
            stale += 1
            if adaptive:
                for name in move_weights:
                    move_weights[name] = max(0.2, move_weights[name] * 0.92)
            if stale >= patience:
                break
        if stats is not None:
            stats.history.append({"step": steps, "penalty": penalty,
                                  "dominant_penalty": _dominant_penalty(current_eval),
                                  "move": best_move, "improved": best_neighbor is not None})

    if stats is not None:
        stats.steps += steps
        if penalty < start_penalty - EPSILON:
            stats.improved += 1
            stats.total_gain += start_penalty - penalty
    return current


def make_improve(rate=LOCAL_SEARCH_RATE, iterations=LOCAL_SEARCH_ITERATIONS,
                 moves="all", strategy="first", neighbors_per_step=NEIGHBORS_PER_STEP,
                 patience=LOCAL_SEARCH_PATIENCE, stats=None, rng=random,
                 guidance="random", adaptive=False):
    if not 0 <= rate <= 1:
        raise ValueError("local_search_rate must be between 0 and 1.")
    _move_names(moves)
    stats = stats if stats is not None else LocalSearchStats()
    holder = {}

    def improve(chromosome, problem):
        stats.calls += 1
        if rng.random() >= rate:
            return chromosome
        evaluator = holder.get("evaluator")
        if evaluator is None or evaluator.problem is not problem:
            evaluator = holder["evaluator"] = Evaluator(problem)
        stats.applied += 1
        return local_search(chromosome, problem, iterations, moves, strategy,
                            neighbors_per_step, patience, evaluator, stats, rng,
                            guidance, adaptive)

    class _Handle:
        @property
        def evaluations(self):
            evaluator = holder.get("evaluator")
            return evaluator.evaluations if evaluator else 0

    return improve, _Handle(), stats


def run_memetic_algorithm(
    local_search_rate=LOCAL_SEARCH_RATE, local_search_iterations=LOCAL_SEARCH_ITERATIONS,
    neighborhood="all", strategy="first", neighbors_per_step=NEIGHBORS_PER_STEP,
    local_search_patience=LOCAL_SEARCH_PATIENCE, guidance="random",
    adaptive_search=False, info=None, **ga_kwargs,
):
    if "improve" in ga_kwargs:
        raise ValueError("run_memetic_algorithm sets 'improve' itself.")
    if local_search_iterations < 0:
        raise ValueError("local_search_iterations cannot be negative.")
    rng = random.Random(ga_kwargs.get("seed"))
    improve, handle, stats = make_improve(
        local_search_rate, local_search_iterations, neighborhood, strategy,
        neighbors_per_step, local_search_patience, rng=rng,
        guidance=guidance, adaptive=adaptive_search)
    inner = {}
    result = run_genetic_algorithm(improve=improve, info=inner, **ga_kwargs)
    inner.update(
        ls_calls=stats.calls, ls_applied=stats.applied, ls_improved=stats.improved,
        ls_steps=stats.steps, ls_gain=stats.total_gain,
        ls_evaluations=handle.evaluations,
        total_evaluations=inner.get("evaluations", 0) + handle.evaluations,
        local_search_history=stats.history,
        move_attempts=dict(stats.move_attempts),
        move_improvements=dict(stats.move_improvements),
        search_guidance=guidance,
        adaptive_search=adaptive_search,
    )
    if isinstance(result, tuple) and len(result) >= 3:
        best_history = result[2]
        average_history = result[3] if len(result) > 3 else None
        inner["optimization_history"] = [
            {"generation": index + 1, "best_fitness": best_value,
             "average_fitness": average_history[index] if average_history is not None else None}
            for index, best_value in enumerate(best_history)
        ]
    if info is not None:
        info.update(inner)
    return result


def compare_ga_ma(problem=None, seed=0, ga_options=None, ma_options=None):
    problem = problem or default_problem()
    ga_options = dict(ga_options or {})
    ma_options = dict(ma_options or {})
    for key in ("seed", "problem", "verbose", "return_stats", "info"):
        ga_options.pop(key, None)
    common = dict(seed=seed, verbose=False, return_stats=True, problem=problem, **ga_options)

    ga_info, ma_info = {}, {}
    ga = run_genetic_algorithm(info=ga_info, **common)
    ma = run_memetic_algorithm(info=ma_info, **ma_options, **common)
    baseline = problem.evaluate(problem.baseline())
    out = {"baseline": baseline}
    for name, (best, fitness, history, average), info in (("ga", ga, ga_info), ("ma", ma, ma_info)):
        evaluation = problem.evaluate(best)
        info.setdefault("total_evaluations", info.get("evaluations", 0))
        out[name] = {
            "chromosome": best, "fitness": fitness, "history": history,
            "average": average, "info": info, "result": evaluation,
            "valid": is_valid_chromosome(best, problem=problem),
        }
    return out


def save_ma_results(best_chromosome, best_fitness, fitness_history,
                    average_history=None, results_dir=None, problem=None):
    results_dir = results_dir or PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    problem = problem or default_problem()
    pd.DataFrame(problem.schedule_records(best_chromosome)).to_csv(
        results_dir / "ma_best_schedule.csv", index=False)
    history = {"generation": range(1, len(fitness_history) + 1),
               "best_fitness": fitness_history}
    if average_history is not None:
        history["average_fitness"] = average_history
    pd.DataFrame(history).to_csv(results_dir / "ma_fitness_history.csv", index=False)
    print(f"\nBest fitness: {best_fitness:.6f}\nSaved in: {results_dir}")


def _print_comparison(out):
    rows = [("Baseline", out["baseline"]["total_penalty"], "-", "-", "-")]
    for label, key in (("GA", "ga"), ("MA", "ma")):
        item = out[key]
        info = item["info"]
        rows.append((label, item["result"]["total_penalty"], info["best_generation"],
                     f"{info['runtime_seconds']:.2f}", info["total_evaluations"]))
    table = pd.DataFrame(rows, columns=["", "penalty", "best generation", "seconds", "evaluations"])
    print(table.to_string(index=False))


if __name__ == "__main__":
    comparison = compare_ga_ma(seed=42)
    _print_comparison(comparison)
    ma = comparison["ma"]
    save_ma_results(ma["chromosome"], ma["fitness"], ma["history"], ma["average"])
    print(schedule_table(ma["chromosome"]).to_string(index=False))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ma["info"].items()})