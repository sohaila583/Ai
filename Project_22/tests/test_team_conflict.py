
from tests.test_valid_schedule import create_valid_test_schedule
from src.validation import load_fixtures, validate_schedule


if __name__ == "__main__":

    schedule = create_valid_test_schedule()
    fixtures = load_fixtures()

    # Make Spain play in both M1 and M2
    fixtures.loc[fixtures["match_id"] == "M2", "team1"] = "Spain"

    print("\n========== TEAM CONFLICT TEST ==========")

    print(
        fixtures[fixtures["match_id"].isin(["M1", "M2"])][
            ["match_id", "team1", "team2"]
        ].to_string(index=False)
    )

    validate_schedule(schedule, fixtures)
