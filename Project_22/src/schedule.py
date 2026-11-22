# src/schedule.py
from datetime import datetime

# Based on test_valid_schedule.py dates
TOURNAMENT_START_DATE = "2027-06-14"
NUMBER_OF_DAYS = 16 

def get_tournament_dates():
    """Returns a list of valid dates for the tournament."""
    start = datetime.strptime(TOURNAMENT_START_DATE, "%Y-%m-%d")
    return [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(NUMBER_OF_DAYS)]

# We need timedelta for the function above
from datetime import timedelta