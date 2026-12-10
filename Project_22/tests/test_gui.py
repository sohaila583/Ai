from gui.app import app, default_form


def test_gui_runs_the_ga():
    form = {**default_form(), "population_size": "20", "max_generations": "10"}
    page = app.test_client().post("/", data=form).get_data(as_text=True)
    assert "Baseline vs GA" in page and "Valid" in page


def test_gui_reports_bad_input():
    form = {**default_form(), "number_of_days": "5"}
    page = app.test_client().post("/", data=form).get_data(as_text=True)
    assert "too short" in page
