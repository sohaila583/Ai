# src/baseline.py
import pandas as pd
from pathlib import Path
from src.problem_config import FIXTURES_PATH, VENUES, TIME_SLOTS, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"

def generate_baseline_schedule():
    """
    Creates a simple, valid schedule by assigning matches 
    sequentially to dates, times, and venues.
    """
    fixtures = pd.read_csv(FIXTURES_PATH)
    
    # We will use the exact dates from Person 1's test_valid_schedule.py
    match_dates = {
        "M1": "2027-06-14", "M2": "2027-06-14", "M3": "2027-06-14", "M4": "2027-06-14",
        "M5": "2027-06-15", "M6": "2027-06-15", "M7": "2027-06-15", "M8": "2027-06-15",
        "M9": "2027-06-19", "M10": "2027-06-19",
        "M11": "2027-06-20", "M12": "2027-06-20",
        "M13": "2027-06-24", "M14": "2027-06-24",
        "M15": "2027-06-29"
    }

    schedule = []
    
    # Assign venues round-robin and alternate time slots to avoid clashes
    for i, row in fixtures.iterrows():
        match_id = row["match_id"]
        
        schedule.append({
            "match_id": match_id,
            "date": match_dates[match_id],
            "time": TIME_SLOTS[i % len(TIME_SLOTS)], # Cycle through 15:00, 18:00, 21:00
            "venue": VENUES[i % len(VENUES)]         # Cycle through 10 venues
        })

    return pd.DataFrame(schedule)

def save_baseline(schedule):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "baseline_schedule.csv"
    schedule.to_csv(path, index=False)
    print(f"\nBaseline schedule saved to: {path}")

if __name__ == "__main__":
    schedule = generate_baseline_schedule()
    print("\n========== BASELINE SCHEDULE ==========")
    print(schedule.to_string(index=False))
    save_baseline(schedule)