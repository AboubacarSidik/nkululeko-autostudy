"""Tests for nkululeko/autostudy/space.py (F5a: search space and changes)."""

import configparser
from pathlib import Path

import pytest
import yaml

from nkululeko.autostudy.compiler import compile_study
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.space import (
    NOT_AVAILABLE,
    UNIVERSE,
    Change,
    ChangeRefused,
    SpaceError,
    apply_change,
    form_key,
    load_space,
    neighbours,
    save_space,
)
from nkululeko.autostudy.validate import load_key_schema, validate_ini

REPO = Path(__file__).resolve().parents[2]


# --- load_space -----------------------------------------------------------------


def test_v1_space_loads_in_universe_order(v1_form):
    space = load_space(v1_form)
    assert [d.name for d in space.dimensions] == [d.name for d in UNIVERSE]
    assert space.get("features.feature_types").values == ("praat", "os")
    assert space.get("svm.C_val").values == (0.1, 1, 10)


def test_unknown_names_and_values_are_all_listed(make_form):
    form = make_form(
        search={
            "search_space": {
                "model.model_type": ["svm", "mlp"],
                "svm.gamma": ["auto"],
                "balancing": ["ros", "adasyn"],
            }
        }
    )
    with pytest.raises(SpaceError) as error:
        load_space(form)
    assert len(error.value.problems) == 3
    assert "model.model_type: value 'mlp' is not allowed" in error.value.problems[0]
    assert error.value.problems[1] == "svm.gamma: unknown dimension"
    assert "balancing: value 'adasyn'" in error.value.problems[2]


def test_a_bool_is_not_a_number(make_form):
    """In Python True == 1, so this needs its own check."""
    form = make_form(search={"search_space": {"svm.C_val": [True]}})
    with pytest.raises(SpaceError, match="value True is not allowed"):
        load_space(form)


def test_repeated_values_are_refused(make_form):
    form = make_form(search={"search_space": {"balancing": ["ros", "ros"]}})
    with pytest.raises(SpaceError, match="must not repeat"):
        load_space(form)


def test_empty_space_while_enabled_is_refused(make_form):
    form = make_form(search={"search_space": {}})
    with pytest.raises(SpaceError, match="search space is empty"):
        load_space(form)


def test_empty_space_while_disabled_is_fine(make_form):
    form = make_form(
        search={
            "search_enabled": False,
            "search_space": {},
            "max_runs": None,
            "patience": None,
        }
    )
    assert load_space(form).dimensions == ()


def test_save_space_writes_dimensions_and_not_available(v1_form, tmp_path):
    path = tmp_path / "search_space.yaml"
    save_space(load_space(v1_form), path)
    data = yaml.safe_load(path.read_text())
    assert data["dimensions"]["features.scale"] == [
        "none",
        "standard",
        "robust",
        "speaker",
    ]
    assert data["not_available"] == NOT_AVAILABLE
    assert set(NOT_AVAILABLE) == {
        "features.selection.k",
        "opensmile ComParE",
        "model mlp",
        "svm.gamma",
    }


# --- apply_change ---------------------------------------------------------------


@pytest.mark.parametrize(
    "change, reason",
    [
        (Change("svm.gamma", "auto"), "not in this study's search space"),
        (Change("balancing", "adasyn"), "is not in the search space"),
        (Change("svm.C_val", 1), "applies to model svm, not xgb"),
        (Change("model.model_type", "xgb"), "already 'xgb'"),
        (Change("features.feature_types", "praat"), "already 'praat'"),
        (Change("features.scale", "speaker"), "already 'speaker'"),
    ],
)
def test_bad_changes_are_refused(v1_form, change, reason):
    with pytest.raises(ChangeRefused, match=reason):
        apply_change(v1_form, change, load_space(v1_form))


def test_apply_change_returns_a_copy(v1_form):
    before = v1_form.model_dump()
    new_form, side_effects = apply_change(
        v1_form, Change("balancing", "smote"), load_space(v1_form)
    )
    assert new_form.balancing == "smote"
    assert side_effects == []
    assert v1_form.model_dump() == before


def test_space_values_become_form_values(v1_form):
    space = load_space(v1_form)
    form, _ = apply_change(v1_form, Change("features.feature_types", "os"), space)
    assert form.features.feature_types == ["os"]
    form, _ = apply_change(v1_form, Change("features.scale", "none"), space)
    assert form.features.scale is None
    form, _ = apply_change(v1_form, Change("xgb.max_depth", 3), space)
    assert form.model.model_params == {"max_depth": 3}


def test_model_change_resets_params_with_a_side_effect(v1_form):
    space = load_space(v1_form)
    tuned, _ = apply_change(v1_form, Change("xgb.max_depth", 3), space)
    form, side_effects = apply_change(tuned, Change("model.model_type", "svm"), space)
    assert form.model.model_type == "svm"
    assert form.model.model_params == {}
    assert side_effects == ["model.model_params reset to {} (were {'max_depth': 3})"]


def test_feature_change_resets_the_subset_with_a_side_effect(make_form):
    form = make_form(features={"feature_subset": ["meanF0Hz", "hnr"]})
    space = load_space(form)
    new_form, side_effects = apply_change(
        form, Change("features.feature_types", "os"), space
    )
    assert new_form.features.feature_subset is None
    assert side_effects == [
        "features.feature_subset reset to null (was ['meanF0Hz', 'hnr'])"
    ]


# --- neighbours and form_key ----------------------------------------------------


def test_neighbours_of_the_baseline(v1_form):
    changes = neighbours(v1_form, load_space(v1_form))
    # 1 feature type + 3 scalings + 2 balancings + 2 models + 6 xgb values.
    assert len(changes) == 14
    assert changes[0] == Change("features.feature_types", "os")
    assert all(not c.dimension.startswith(("svm.", "knn.")) for c in changes)
    assert Change("xgb.max_depth", 6) in changes  # unset counts as different


def test_form_key_ignores_study_and_search(v1_form, make_form):
    other = make_form(
        study={"title": "another title"}, search={"max_runs": 3, "patience": 1}
    )
    assert form_key(other) == form_key(v1_form)
    changed, _ = apply_change(v1_form, Change("balancing", "ros"), load_space(v1_form))
    assert form_key(changed) != form_key(v1_form)


def model_forms(form, space):
    """The form plus one variant per other model in the space."""
    forms = [form]
    for model in space.get("model.model_type").values:
        if model != form.model.model_type:
            forms.append(
                apply_change(form, Change("model.model_type", model), space)[0]
            )
    return forms


def expected_ini_value(change: Change) -> str | None:
    """What the compiled INI should hold for a change (None: key absent)."""
    if change.dimension == "features.feature_types":
        return repr([change.value])
    if change.value == "none":
        return None
    return str(change.value)


INI_KEY = {
    "features.feature_types": ("FEATS", "type"),
    "features.scale": ("FEATS", "scale"),
    "balancing": ("FEATS", "balancing"),
    "model.model_type": ("MODEL", "type"),
}


def ini_key(dimension: str) -> tuple[str, str]:
    """The INI section and key a dimension is written to."""
    if dimension in INI_KEY:
        return INI_KEY[dimension]
    return ("MODEL", dimension.split(".")[1])  # e.g. svm.C_val -> MODEL.C_val


def test_every_neighbour_compiles_validates_and_stays_locked(v1_form, tmp_path):
    """Every value of space v1 is compiled at least once (F4 doesn't check
    model parameter values, so this is their check).

    Neighbours of the baseline and of the baseline switched to each other
    model, so every model parameter is reached. Each INI must pass F4 and
    the known traps, must not name the test file, and must give the same
    divergences as the baseline (Decision 9: no new compiler correction).
    """
    registry = load_registry(REPO / "data")
    schema = load_key_schema()
    space = load_space(v1_form)
    base = compile_study(v1_form, registry, tmp_path / "base", "search", [0])
    official_test = registry.get("dementianet").meta.official_split.test
    seen = set()
    for start in model_forms(v1_form, space):
        for change in neighbours(start, space):
            form, _ = apply_change(start, change, space)
            out = tmp_path / f"n{len(seen)}"
            study = compile_study(form, registry, out, "search", [0])
            text = study.ini_paths[0].read_text()
            cfg = configparser.ConfigParser()
            cfg.read_string(text)
            assert validate_ini(cfg, schema) == [], change
            assert official_test not in text
            assert str(study.split_paths["test"]) not in text
            assert study.divergences == base.divergences, change
            section, key = ini_key(change.dimension)
            assert cfg[section].get(key) == expected_ini_value(change), change
            seen.add((change.dimension, change.value))
    # Every value is compiled: the baseline's own three by `base`, the rest here.
    every = {(d.name, v) for d in space.dimensions for v in d.values}
    assert every - seen == {
        ("features.feature_types", "praat"),
        ("features.scale", "speaker"),
        ("balancing", "none"),
    }
