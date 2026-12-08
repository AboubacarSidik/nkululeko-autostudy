"""Tests for nkululeko/autostudy/rules.py (F3a: refusal and correction rules R1–R9)."""

import configparser
from pathlib import Path

import pandas as pd
import pytest

from nkululeko.autostudy.form import Selection, load_form
from nkululeko.autostudy.rules import (
    FORM_RULES,
    MIN_SEEDS,
    CompileError,
    Divergence,
    apply_rules,
    never_written,
    r1_speaker_split,
    r2_choose_on_validation,
    r3_mean_ci,
    r4_train_only_selection,
    r5_balance_train_only,
    r6_twenty_seeds,
    r7_speaker_ids,
    r8_supported,
    r9_power,
)
from nkululeko.autostudy.validate_values import BALANCING_METHODS

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "autostudy" / "dementianet_form.yaml"


@pytest.fixture
def form():
    """The example form: it follows every rule, so no rule should fire."""
    return load_form(EXAMPLE)


@pytest.fixture
def resampled(form):
    """The example form with a resampled split (needed by R1)."""
    form.split.split_mode = "speaker_resample"
    form.split.official_split = None
    form.split.test_share = 0.2
    form.split.dev_share = 0.2
    return form


def test_clean_form_triggers_no_rule(form):
    result = apply_rules(form)
    assert result.divergences == []
    assert result.problems == []
    assert result.form == form


# --- One test per correcting rule ---------------------------------------------


def test_r1_random_split_becomes_speaker_resample(resampled):
    resampled.split.split_mode = "random"
    result = r1_speaker_split(resampled)
    assert result.form.split.split_mode == "speaker_resample"
    assert result.form.split.test_share == 0.2  # shares kept
    assert [d.rule for d in result.divergences] == ["R1"]
    assert resampled.split.split_mode == "random"  # the input is not changed


def test_r1_leaves_speaker_splits_alone(form, resampled):
    assert r1_speaker_split(form).divergences == []
    assert r1_speaker_split(resampled).divergences == []


def test_r2_choose_on_test_moves_to_validation(form):
    assert r2_choose_on_validation(form).divergences == []
    form.evaluation.choose_on = "test"
    result = r2_choose_on_validation(form)
    assert result.form.evaluation.choose_on == "validation"
    assert result.divergences[0] == Divergence(
        "R2",
        "choose_on = test",
        "choose_on = validation",
        "choosing settings by test score makes the test score optimistic",
    )


def test_r3_best_seed_becomes_mean_ci(form):
    assert r3_mean_ci(form).divergences == []
    form.evaluation.report = "best_seed"
    result = r3_mean_ci(form)
    assert result.form.evaluation.report == "mean_ci"
    assert [d.rule for d in result.divergences] == ["R3"]


def test_r4_selection_on_all_data_becomes_train(form):
    assert r4_train_only_selection(form).divergences == []
    form.features.sample_selection = "all"
    result = r4_train_only_selection(form)
    assert result.form.features.sample_selection == "train"
    assert result.divergences[0].applied == "EXP.sample_selection = train"


@pytest.mark.parametrize("method", BALANCING_METHODS)
def test_r5_has_nothing_to_correct(form, method):
    form.balancing = method
    result = r5_balance_train_only(form)
    assert result.divergences == [] and result.problems == []


def test_r6_raises_seeds_to_twenty(form):
    assert r6_twenty_seeds(form).divergences == []
    form.evaluation.seeds = 5
    result = r6_twenty_seeds(form)
    assert result.form.evaluation.seeds == MIN_SEEDS == 20
    assert result.divergences[0].requested == "seeds = 5"


# --- Refusing rules -----------------------------------------------------------


def test_r7_missing_speaker_ids_stop(form):
    good = pd.DataFrame({"speaker": ["a", "b"]})
    assert r7_speaker_ids(form, {"train": good}).problems == []
    bad = pd.DataFrame({"speaker": ["a", None, ""]})
    problems = r7_speaker_ids(form, {"train": good, "test": bad}).problems
    assert problems == [
        "test: 2 rows have no speaker ID in 'speaker' (R7: speaker IDs are required)"
    ]
    no_column = r7_speaker_ids(form, {"dev": pd.DataFrame({"file": ["x"]})})
    assert "no speaker column 'speaker'" in no_column.problems[0]


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda f: setattr(f.model, "model_type", "svmm"), "model.model_type"),
        (
            lambda f: setattr(f.features, "feature_types", ["wav2vec3"]),
            "features.feature_types",
        ),
        (lambda f: setattr(f.features, "scale", "zscore"), "features.scale"),
        (
            lambda f: f.model.model_params.update(tuning_params="['C_val']"),
            "model.model_params.tuning_params",
        ),
        (
            lambda f: f.model.model_params.update(random_seed=1),
            "model.model_params.random_seed",
        ),
        (lambda f: setattr(f.data, "extra_datasets", ["x"]), "data.extra_datasets"),
        (lambda f: setattr(f.preprocessing, "resample_hz", 16000), "resample_hz"),
        (lambda f: setattr(f.preprocessing, "segment", "silero"), "segment"),
    ],
)
def test_r8_unknown_or_unsupported_stops(form, change, expected):
    change(form)
    problems = r8_supported(form).problems
    assert len(problems) == 1
    assert expected in problems[0] and problems[0].endswith("(R8)")


def test_r8_selection_needs_f10(form):
    form.features.selection = Selection(method="xgb", k=15)
    problems = r8_supported(form).problems
    assert problems == [
        "features.selection: in-fold top-k selection needs F10, "
        "which is not built yet (R8)"
    ]


def test_r9_power_note():
    assert r9_power(59) == []  # DementiaBank
    assert r9_power(30) == []
    note = r9_power(25)  # DementiaNet
    assert note == [
        "under-powered: the test set has 25 speakers (fewer than 30); "
        "expect a wide interval (R9)"
    ]


# --- All rules together -------------------------------------------------------


def test_leaky_form_gives_one_divergence_per_rule(resampled):
    resampled.split.split_mode = "random"
    resampled.evaluation.choose_on = "test"
    resampled.evaluation.report = "best_seed"
    resampled.evaluation.seeds = 5
    resampled.features.sample_selection = "all"
    result = apply_rules(resampled)
    assert [d.rule for d in result.divergences] == ["R1", "R2", "R3", "R4", "R6"]
    assert result.problems == []
    fixed = result.form
    assert fixed.split.split_mode == "speaker_resample"
    assert fixed.evaluation.choose_on == "validation"
    assert fixed.evaluation.report == "mean_ci"
    assert fixed.evaluation.seeds == 20
    assert fixed.features.sample_selection == "train"
    assert resampled.evaluation.seeds == 5  # the input form is not changed


def test_rules_run_in_a_fixed_order():
    names = [rule.__name__[:2] for rule in FORM_RULES]
    assert names == ["r1", "r2", "r3", "r4", "r5", "r6", "r8"]


def test_compile_error_lists_every_problem():
    error = CompileError(["first", "second"])
    assert error.problems == ["first", "second"]
    assert str(error) == "cannot compile the study:\n- first\n- second"


# --- Settings never written ---------------------------------------------------


def parse(text: str) -> configparser.ConfigParser:
    """Read INI text."""
    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    return cfg


def test_never_written_accepts_a_clean_ini():
    cfg = parse(
        "[EXP]\nsample_selection = train\n"
        "[DATA]\ntrain.split_strategy = train\ndev.split_strategy = test\n"
        "[FEATS]\nbalancing = smote\n[MODEL]\ntype = xgb\n"
    )
    assert never_written(cfg) == []


@pytest.mark.parametrize(
    "text, found",
    [
        ("[EXP]\nbalancing = smote\n", "[EXP] balancing = smote"),
        ("[EXP]\nsample_selection = all\n", "[EXP] sample_selection = all"),
        ("[EXPL]\nsample_selection = train\n", "[EXPL] sample_selection = train"),
        ("[RESAMPLE]\nsample_selection = all\n", "[RESAMPLE] sample_selection = all"),
        ("[DATA]\nx.split_strategy = random\n", "[DATA] x.split_strategy = random"),
        (
            "[DATA]\nx.split_strategy = 'speaker_split'\n",
            "[DATA] x.split_strategy = speaker_split",
        ),
        ("[MODEL]\nk_fold_cross = 5\n", "[MODEL] k_fold_cross = 5"),
        ("[MODEL]\nloso = True\n", "[MODEL] loso = True"),
    ],
)
def test_never_written_finds_forbidden_settings(text, found):
    assert never_written(parse(text)) == [found]
