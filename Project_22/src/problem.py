"""
Tournament problem definition used by the Genetic Algorithm and the GUI.

All inputs (teams, venues, time slots, dates, rest rules) live in one object,
so the user can change them without editing the code. The default object
reproduces the settings in problem_config.py and fixtures.csv.

The soft penalties come from penalty_calculator.py (shared by the project).
The hard constraints are the same rules as validation.py, rewritten without
pandas so that thousands of schedules can be scored per second.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from src.problem_config import (
    FIXTURES_PATH, VENUES, TIME_SLOTS, MINIMUM_REST_DAYS,
    MATCH_DURATION_HOURS, generate_team_preferred_venues,
)
from src.schedule import TOURNAMENT_START_DATE, NUMBER_OF_DAYS
from src.penalty_calculator import calculate_total_penalty


def _round_name(matches_in_round):
    return {1: "Final", 2: "Semi-final", 4: "Quarter-final"}.get(
        matches_in_round, f"Round of {matches_in_round * 2}")


def build_knockout_fixtures(teams):
    """
    Builds knockout fixtures from a list of teams in bracket order:
    teams[0] vs teams[1], teams[2] vs teams[3], and so on.
    """
    count = len(teams)
    if count < 4 or count & (count - 1):
        raise ValueError("The number of teams must be 4, 8, 16, 32, ...")
    if len(set(teams)) != count:
        raise ValueError("Team names must be unique.")

    fixtures = []
    for i in range(count // 2):
        fixtures.append({
            "match_id": f"M{i + 1}", "round": _round_name(count // 2),
            "team1": teams[2 * i], "team2": teams[2 * i + 1],
            "depends_on": "",
        })

    previous = [f["match_id"] for f in fixtures]
    while len(previous) > 1:
        current = []
        for i in range(len(previous) // 2):
            a, b = previous[2 * i], previous[2 * i + 1]
            match_id = f"M{len(fixtures) + 1}"
            fixtures.append({
                "match_id": match_id, "round": _round_name(len(previous) // 2),
                "team1": f"Winner_{a}", "team2": f"Winner_{b}",
                "depends_on": f"{a},{b}",
            })
            current.append(match_id)
        previous = current
    return fixtures


@dataclass
class TournamentProblem:
    fixtures: list
    venues: list
    time_slots: list
    start_date: str
    number_of_days: int
    min_rest_days: int
    match_duration_hours: float
    preferred_venues: dict
    is_default: bool = False

    def __post_init__(self):
        if not self.venues or len(set(self.venues)) != len(self.venues):
            raise ValueError("Venues must be non-empty and unique.")
        if not self.time_slots or len(set(self.time_slots)) != len(self.time_slots):
            raise ValueError("Time slots must be non-empty and unique.")
        for slot in self.time_slots:
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", slot):
                raise ValueError(f"Invalid time slot '{slot}'. Use HH:MM.")
        if self.number_of_days < 1 or self.min_rest_days < 0 or self.match_duration_hours <= 0:
            raise ValueError("Days and match duration must be positive; rest cannot be negative.")
        for team, venue in self.preferred_venues.items():
            if venue not in self.venues:
                raise ValueError(f"Preferred venue of {team} is not in the venue list: {venue}")

        start = datetime.strptime(self.start_date, "%Y-%m-%d")
        self.dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d")
                      for i in range(self.number_of_days)]
        # Kick-off times as hours from the first day, in chronological order.
        self.hour_of = {}
        for d, date in enumerate(self.dates):
            for slot in self.time_slots:
                hours, minutes = slot.split(":")
                self.hour_of[(date, slot)] = d * 24 + int(hours) + int(minutes) / 60
        self.starts = sorted(self.hour_of, key=self.hour_of.get)

        # Fixtures are listed so that dependencies come before dependants.
        self.match_ids = [str(f["match_id"]) for f in self.fixtures]
        self.dependencies = {}
        for f in self.fixtures:
            text = f.get("depends_on")
            text = "" if text is None or (isinstance(text, float)) else str(text)
            self.dependencies[str(f["match_id"])] = [d.strip() for d in text.split(",") if d.strip()]
        self.gap_hours = self.match_duration_hours + self.min_rest_days * 24
        self._compute_latest_starts()

    def _compute_latest_starts(self):
        """Latest kick-off of each match that still leaves room for later rounds."""
        self.latest = {m: self.hour_of[self.starts[-1]] for m in self.match_ids}
        for match_id in reversed(self.match_ids):
            for dep in self.dependencies[match_id]:
                limit = self.latest[match_id] - self.gap_hours
                usable = [self.hour_of[s] for s in self.starts if self.hour_of[s] <= limit]
                if not usable:
                    raise ValueError(
                        "The tournament period is too short for the required rest days. "
                        "Increase the number of days or reduce the rest days.")
                self.latest[dep] = min(self.latest[dep], usable[-1])
        first_round = sum(1 for m in self.match_ids if not self.dependencies[m])
        latest_first = max(self.latest[m] for m in self.match_ids if not self.dependencies[m])
        capacity = sum(1 for s in self.starts if self.hour_of[s] <= latest_first) * len(self.venues)
        if capacity < first_round:
            raise ValueError("Not enough date/time/venue slots for the first round.")

    @classmethod
    def default(cls):
        fixtures = pd.read_csv(FIXTURES_PATH).fillna({"depends_on": ""}).to_dict("records")
        return cls(
            fixtures=fixtures, venues=list(VENUES), time_slots=list(TIME_SLOTS),
            start_date=TOURNAMENT_START_DATE, number_of_days=NUMBER_OF_DAYS,
            min_rest_days=MINIMUM_REST_DAYS, match_duration_hours=MATCH_DURATION_HOURS,
            preferred_venues=generate_team_preferred_venues(), is_default=True,
        )

    # ---------------------------------------------------------------- checks

    def hard_violations(self, chromosome):
        """Returns a list of readable hard-constraint violations."""
        errors = []
        for extra in sorted(set(chromosome) - set(self.match_ids)):
            errors.append(f"Unexpected match: {extra}")

        starts, used, team_times = {}, {}, {}
        for fixture, match_id in zip(self.fixtures, self.match_ids):
            gene = chromosome.get(match_id)
            if not gene:
                errors.append(f"Missing match: {match_id}")
                continue
            date, time, venue = gene.get("date"), gene.get("time"), gene.get("venue")
            if venue not in self.venues:
                errors.append(f"Invalid venue for {match_id}")
            if time not in self.time_slots:
                errors.append(f"Invalid time slot for {match_id}")
            if date not in self.dates:
                errors.append(f"Date outside the tournament period for {match_id}")
            hour = self.hour_of.get((date, time))
            if hour is None:
                continue
            starts[match_id] = hour
            if venue in self.venues:
                key = (date, time, venue)
                for other in used.setdefault(key, []):
                    errors.append(f"Venue conflict: {other} and {match_id}")
                used[key].append(match_id)
            for team in (fixture["team1"], fixture["team2"]):
                if str(team).startswith("Winner_"):
                    continue
                for other, other_hour in team_times.setdefault(team, []):
                    if abs(hour - other_hour) < self.match_duration_hours:
                        errors.append(f"Team conflict: {team} in {other} and {match_id}")
                team_times[team].append((match_id, hour))

        for match_id, hour in starts.items():
            for dep in self.dependencies.get(match_id, []):
                if dep not in starts:
                    errors.append(f"{match_id} depends on unscheduled match {dep}")
                    continue
                if hour <= starts[dep]:
                    errors.append(f"{match_id} is not after {dep}")
                if hour - starts[dep] < self.gap_hours - 1e-9:
                    errors.append(f"Insufficient rest between {dep} and {match_id}")
        return errors

    def evaluate(self, chromosome):
        """Penalty breakdown and fitness = 1 / (1 + total penalty)."""
        schedule = self.schedule_records(chromosome)
        preferred = []
        for fixture in self.fixtures:
            gene = chromosome.get(str(fixture["match_id"]))
            if not gene:
                continue
            for team in (fixture["team1"], fixture["team2"]):
                wanted = self.preferred_venues.get(team)
                if wanted and gene.get("venue") != wanted:
                    preferred.append((fixture["match_id"], team))
        errors = self.hard_violations(chromosome)
        result = calculate_total_penalty(
            schedule, self.fixtures, preferred, self.dates, len(errors),
            venues=self.venues, time_slots=self.time_slots,
            min_rest_days=self.min_rest_days,
            match_duration_hours=self.match_duration_hours,
        )
        result["preferred_venue_violation_count"] = len(preferred)
        result["errors"] = errors
        result["valid"] = not errors
        return result

    def schedule_records(self, chromosome):
        return [{"match_id": m, **chromosome[m]} for m in self.match_ids if chromosome.get(m)]

    def baseline(self):
        """
        Simple non-optimised schedule used for comparison. For the default
        problem it is the project's baseline.py schedule. For user input,
        each match takes the earliest feasible kick-off.
        """
        if self.is_default:
            from src.baseline import generate_baseline_schedule
            return {r["match_id"]: {k: r[k] for k in ("date", "time", "venue")}
                    for r in generate_baseline_schedule().to_dict("records")}

        chromosome, used = {}, set()
        for index, match_id in enumerate(self.match_ids):
            earliest = max((self.hour_of[(chromosome[d]["date"], chromosome[d]["time"])]
                            + self.gap_hours for d in self.dependencies[match_id]), default=0)
            n = len(self.venues)
            options = ((date, time, self.venues[(index + k) % n])
                       for date, time in self.starts
                       if self.hour_of[(date, time)] >= earliest
                       for k in range(n))
            slot = next((o for o in options if o not in used), None)
            if slot is None:
                raise ValueError("No free slot for the baseline schedule. Add days or venues.")
            used.add(slot)
            chromosome[match_id] = dict(zip(("date", "time", "venue"), slot))
        return chromosome
