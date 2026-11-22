
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FIXTURES_PATH = PROCESSED_DIR / "fixtures.csv"
SEED_RANKING_PATH = PROCESSED_DIR / "seed_ranking.csv"


# Tournament information

NUMBER_OF_TEAMS = 16
NUMBER_OF_MATCHES = 15

ROUNDS = [
    "Round of 16",
    "Quarter-final",
    "Semi-final",
    "Final"
]


# Scheduling assumptions

NUMBER_OF_VENUES = 10

VENUES = [
    "Olympiastadion Berlin",
    "Allianz Arena Munich",
    "BVB Stadion Dortmund",
    "Stuttgart Arena",
    "Arena AufSchalke",
    "Volksparkstadion Hamburg",
    "Düsseldorf Arena",
    "Frankfurt Arena",
    "Cologne Stadium",
    "Leipzig Stadium"
]

TIME_SLOTS = [
    "15:00",
    "18:00",
    "21:00"
]

MATCH_DURATION_HOURS = 2

MINIMUM_REST_DAYS = 3


# Genetic Algorithm parameters

POPULATION_SIZE = 100
MAX_GENERATIONS = 200

CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1

ELITISM_COUNT = 2


# Memetic Algorithm parameters

LOCAL_SEARCH_RATE = 0.2
LOCAL_SEARCH_ITERATIONS = 20


# Preferred venue assignment

def generate_team_preferred_venues():

    fixtures = pd.read_csv(FIXTURES_PATH)

    teams = []

    for _, match in fixtures.iterrows():

        for column in ["team1", "team2"]:

            team = match[column]

            if pd.notna(team) and not str(team).startswith("Winner_"):

                if team not in teams:
                    teams.append(team)

    teams.sort()

    if len(teams) != NUMBER_OF_TEAMS:
        raise ValueError(
            f"Expected {NUMBER_OF_TEAMS} teams, found {len(teams)}."
        )

    preferred_venues = {
        team: VENUES[index % len(VENUES)]
        for index, team in enumerate(teams)
    }

    return preferred_venues


# Configuration validation

def validate_configuration():
    if len(VENUES) != NUMBER_OF_VENUES or len(set(VENUES)) != NUMBER_OF_VENUES:
      raise ValueError("Venue configuration must contain 10 unique venues.")

    if not FIXTURES_PATH.exists():
        raise FileNotFoundError(
            "fixtures.csv not found. Run fixture_generator.py first."
        )
    
    if not SEED_RANKING_PATH.exists():
        raise FileNotFoundError(
            "seed_ranking.csv not found. Run fixture_generator.py first."
        )

    fixtures = pd.read_csv(FIXTURES_PATH)
    ranking = pd.read_csv(SEED_RANKING_PATH)

    if len(ranking) != NUMBER_OF_TEAMS:
        raise ValueError("Expected exactly 16 qualified teams.")

    if len(fixtures) != NUMBER_OF_MATCHES:
        raise ValueError("Expected exactly 15 tournament matches.")
    if not TIME_SLOTS or len(TIME_SLOTS) != len(set(TIME_SLOTS)):
      raise ValueError("Time slots must be non-empty and unique.")
    if "depends_on" not in fixtures.columns:
     raise ValueError("Fixtures must contain a depends_on column.")

    if sorted(ranking["Seed"].tolist()) != list(range(1, 17)):
      raise ValueError("Team seeds must contain exactly 1 to 16.")

    if fixtures["match_id"].tolist() != [
        f"M{i}" for i in range(1, 16)
    ]:
        raise ValueError("Fixture IDs must run from M1 to M15.")

    print("Configuration validation successful.")
    print("Teams:", NUMBER_OF_TEAMS)
    print("Matches:", NUMBER_OF_MATCHES)
    print("Venues:", len(VENUES))
    print("Time slots:", TIME_SLOTS)


if __name__ == "__main__":

    validate_configuration()

    preferred_venues = generate_team_preferred_venues()

    print("\n========== TEAM PREFERRED VENUES ==========")

    for team, venue in preferred_venues.items():
        print(f"{team}: {venue}")
