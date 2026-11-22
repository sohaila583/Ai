
from src.representation import (
    generate_random_chromosome, 
    chromosome_to_dataframe, 
    repair_chromosome,
    generate_baseline_chromosome,
    generate_mixed_population
)
from src.schedule import get_tournament_dates
from src.validation import validate_schedule
import pandas as pd

if __name__ == "__main__":
    valid_dates = get_tournament_dates()
    
    print("--- 1. Testing Baseline Chromosome ---")
    baseline_chromo = generate_baseline_chromosome()
    baseline_df = chromosome_to_dataframe(baseline_chromo)
    
    # This should pass with 0 errors!
    validate_schedule(baseline_df, verbose=True)
    
    print("\n--- 2. Testing Mixed Population Generation ---")
    population = generate_mixed_population(population_size=10, valid_dates=valid_dates)
    print(f"Successfully generated a population of {len(population)} chromosomes.")
    
    # Check the first one (should be the perfect baseline)
    print("\nValidating first chromosome in population:")
    validate_schedule(chromosome_to_dataframe(population[0]), verbose=True)