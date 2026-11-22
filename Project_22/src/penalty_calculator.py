
from collections import Counter
from src.problem_config import VENUES

# Weights for soft constraints (tune these later if needed)
WEIGHT_PREFERRED_VENUE = 10
WEIGHT_VENUE_DISTRIBUTION = 5
WEIGHT_DAILY_DISTRIBUTION = 5

def calculate_venue_distribution_penalty(schedule):
    """Penalize if matches are not evenly distributed across venues."""
    counts = Counter(match["venue"] for match in schedule)
    # Calculate variance from ideal distribution (15 matches / 10 venues = 1.5)
    ideal = len(schedule) / len(VENUES)
    penalty = sum(abs(count - ideal) for count in counts.values())
    return penalty * WEIGHT_VENUE_DISTRIBUTION

def calculate_daily_distribution_penalty(schedule):
    """Penalize if matches are not evenly distributed across days."""
    counts = Counter(match["date"] for match in schedule)
    ideal = len(schedule) / len(counts) if counts else 0
    penalty = sum(abs(count - ideal) for count in counts.values())
    return penalty * WEIGHT_DAILY_DISTRIBUTION

def calculate_total_penalty(schedule, fixtures, preferred_venue_violations):
    """
    Combines all soft constraint penalties.
    `preferred_venue_violations` comes from constraints.check_preferred_venue_violations
    """
    penalty = 0
    
    # 1. Preferred Venue Penalty
    penalty += len(preferred_venue_violations) * WEIGHT_PREFERRED_VENUE
    
    # 2. Venue Distribution Penalty
    penalty += calculate_venue_distribution_penalty(schedule)
    
    # 3. Daily Distribution Penalty
    penalty += calculate_daily_distribution_penalty(schedule)
    
    return {
        "preferred_venue_penalty": len(preferred_venue_violations) * WEIGHT_PREFERRED_VENUE,
        "venue_distribution_penalty": calculate_venue_distribution_penalty(schedule),
        "daily_distribution_penalty": calculate_daily_distribution_penalty(schedule),
        "total_penalty": penalty
    }