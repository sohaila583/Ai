import pytest

from gui.app import app, default_form


@pytest.mark.parametrize("address, title", [
    ("/ga", "Baseline vs GA"), ("/ma", "Baseline vs MA"),
    ("/compare", "Baseline vs GA vs MA")])
def test_each_page_runs_its_own_algorithm(address, title):
    form = {**default_form(), "population_size": "10", "max_generations": "4",
            "local_search_iterations": "5"}
    page = app.test_client().post(address, data=form).get_data(as_text=True)
    assert title in page and "Valid" in page


@pytest.mark.parametrize("address", ["/", "/ga", "/ma", "/compare"])
def test_every_page_opens(address):
    assert app.test_client().get(address).status_code == 200


def test_ga_page_has_no_memetic_parameters():
    page = app.test_client().get("/ga").get_data(as_text=True)
    assert "local_search_rate" not in page


@pytest.mark.parametrize("address", ["/ma", "/compare"])
def test_ma_and_compare_pages_show_memetic_parameters(address):
    page = app.test_client().get(address).get_data(as_text=True)
    assert "local_search_rate" in page


def test_the_address_decides_the_algorithm():
    form = {**default_form(), "population_size": "10", "max_generations": "4",
            "algorithm": "compare"}
    page = app.test_client().post("/ga", data=form).get_data(as_text=True)
    assert "Baseline vs GA<" in page and "Baseline vs GA vs MA" not in page


def test_ma_page_rejects_a_bad_local_search_rate():
    form = {**default_form(), "local_search_rate": "2"}
    page = app.test_client().post("/ma", data=form).get_data(as_text=True)
    assert "local search rate" in page


def test_comparison_page_shows_all_three_schedules():
    client = app.test_client()
    form = {**default_form(), "population_size": "10", "max_generations": "4",
            "local_search_iterations": "5", "runs": "2"}
    page = client.post("/compare", data=form).get_data(as_text=True)
    assert "Efficiency over 2 run(s)" in page
    for name in ("Baseline", "GA", "MA"):
        assert f"Calendar ({name} schedule)" in page
        assert client.get(f"/schedule_{name.lower()}.csv").status_code == 200
