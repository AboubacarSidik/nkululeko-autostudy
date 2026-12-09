"""pytest settings and shared fixtures for the autostudy tests."""

from pathlib import Path

import pytest
import yaml

from nkululeko.autostudy.form import StudyForm, load_form

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "autostudy"


def pytest_configure(config):
    """Register the "slow" marker used by the runner's real-Nkululeko test."""
    config.addinivalue_line(
        "markers", "slow: runs the real Nkululeko (about 15 seconds, no GPU)"
    )


# --- Shared by the F5 tests (test_space.py, test_proposer.py) --------------------


def searching_form(name: str = "dementianet", **groups: dict) -> StudyForm:
    """An example form with the search enabled and the v1 space.

    Each keyword updates one group of the form, e.g.
    ``features={"feature_subset": ["a"]}``.
    """
    data = load_form(EXAMPLES / f"{name}_form.yaml").model_dump(mode="python")
    data["search"].update(
        search_enabled=True,
        max_runs=40,
        patience=8,
        search_space=yaml.safe_load(
            (EXAMPLES / "search_space_v1.yaml").read_text(encoding="utf-8")
        ),
    )
    for group, fields in groups.items():
        data[group].update(fields)
    return StudyForm.model_validate(data)


@pytest.fixture
def make_form():
    """The function searching_form, for tests that need a variant."""
    return searching_form


@pytest.fixture
def v1_form() -> StudyForm:
    """The DementiaNet example (praat, speaker scaling, xgb) with space v1."""
    return searching_form()
