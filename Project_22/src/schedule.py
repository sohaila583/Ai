from datetime import datetime, timedelta

TOURNAMENT_START_DATE = "2027-06-14"
NUMBER_OF_DAYS = 16

def get_tournament_dates():
    start = datetime.strptime(TOURNAMENT_START_DATE, "%Y-%m-%d")
    return [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(NUMBER_OF_DAYS)]
