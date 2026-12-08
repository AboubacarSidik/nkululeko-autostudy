"""Refusal and correction rules R1–R9, applied by the compiler (F3).

A study form may ask for something that makes the result untrustworthy, such
as a random split or choosing settings on the test set. The compiler never
runs such a request as asked. Each rule here either corrects the form and
records a ``Divergence`` (what was asked, what was applied, which rule, why),
or reports a problem that stops compilation. The original form is never
changed: ``apply_rules`` works on a copy.

R7 and R9 need the data, so the compiler calls them after loading it.
``never_written`` checks a compiled INI for settings the compiler must never
write.
"""

import configparser
import fnmatch
from dataclasses import dataclass, field

import pandas as pd

from nkululeko.autostudy.form import StudyForm
from nkululeko.autostudy.splits import check_speaker_ids
from nkululeko.autostudy.validate_values import (
    check_feature_types,
    check_model_type,
    check_scale,
)

# R6 and S4: final results use at least this many seeds.
MIN_SEEDS = 20

# R9: fewer test speakers than this gives an "under-powered" note (not a
# refusal). The report adds S8's CI-width flag.
MIN_TEST_SPEAKERS = 30

# Model parameters a form may not set. The first four make Nkululeko use
# folds that ignore speakers (S2; fixed upstream by F12, not merged yet).
# random_seed is set by the compiler only.
FORBIDDEN_MODEL_PARAMS = (
    "tuning_params",
    "k_fold_cross",
    "loso",
    "logo",
    "random_seed",
)

# (section, key pattern, value or None for any value) that no compiled INI may
# contain. Keys use ConfigParser's lower case.
NEVER_WRITE = (
    # A no-op in Nkululeko (balance.py, DataBalancer.balance_data): only
    # FEATS.balancing balances, and it balances training data only.
    ("EXP", "balancing", None),
    # Ignored by Nkululeko (F4 findings): only EXP.sample_selection ranks.
    ("EXPL", "sample_selection", None),
    ("RESAMPLE", "sample_selection", None),
    ("PLOT", "sample_selection", None),
    ("SEGMENT", "sample_selection", None),
    # R4 / S6: feature ranking on all data leaks the test set.
    ("EXP", "sample_selection", "all"),
    # Nkululeko's own splits, which nobody checks for speaker overlap (S1).
    ("DATA", "*.split_strategy", "random"),
    ("DATA", "*.split_strategy", "speaker_split"),
    ("DATA", "*.split_strategy", "balanced"),
    # Speaker-blind folds (S2).
    ("MODEL", "tuning_params", None),
    ("MODEL", "k_fold_cross", None),
    ("MODEL", "loso", None),
    ("MODEL", "logo", None),
)


@dataclass(frozen=True)
class Divergence:
    """One place where the compiled study differs from what was asked."""

    rule: str  # "R1" ... "R9" or "S1" ... "S8"
    requested: str
    applied: str
    reason: str


class CompileError(Exception):
    """The form cannot be compiled. Lists every problem at once."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("cannot compile the study:\n- " + "\n- ".join(problems))


@dataclass
class RuleResult:
    """What applying rules gave: the corrected form and what was found."""

    form: StudyForm
    divergences: list[Divergence] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# --- Correcting rules: each takes a form and returns a corrected copy ----------


def r1_speaker_split(form: StudyForm) -> RuleResult:
    """R1: a split that ignores speakers becomes a speaker-disjoint split."""
    if form.split.split_mode != "random":
        return RuleResult(form)
    fixed = form.model_copy(deep=True)
    fixed.split.split_mode = "speaker_resample"
    return RuleResult(
        fixed,
        [
            Divergence(
                "R1",
                "split_mode = random",
                "split_mode = speaker_resample (same test_share and dev_share)",
                "a random split puts one speaker's recordings on both sides, "
                "so the model can recognise the voice instead of the condition",
            )
        ],
    )


def r2_choose_on_validation(form: StudyForm) -> RuleResult:
    """R2: settings are chosen on the validation split, never on test."""
    if form.evaluation.choose_on != "test":
        return RuleResult(form)
    fixed = form.model_copy(deep=True)
    fixed.evaluation.choose_on = "validation"
    return RuleResult(
        fixed,
        [
            Divergence(
                "R2",
                "choose_on = test",
                "choose_on = validation",
                "choosing settings by test score makes the test score optimistic",
            )
        ],
    )


def r3_mean_ci(form: StudyForm) -> RuleResult:
    """R3: report mean and 95% CI over seeds, never the best seed."""
    if form.evaluation.report != "best_seed":
        return RuleResult(form)
    fixed = form.model_copy(deep=True)
    fixed.evaluation.report = "mean_ci"
    return RuleResult(
        fixed,
        [
            Divergence(
                "R3",
                "report = best_seed",
                "report = mean_ci",
                "the best of many seeds is a lucky draw, not the expected result",
            )
        ],
    )


def r4_train_only_selection(form: StudyForm) -> RuleResult:
    """R4 / S6: features are ranked and selected on training data only."""
    if form.features.sample_selection != "all":
        return RuleResult(form)
    fixed = form.model_copy(deep=True)
    fixed.features.sample_selection = "train"
    return RuleResult(
        fixed,
        [
            Divergence(
                "R4",
                "sample_selection = all",
                "EXP.sample_selection = train",
                "ranking features on train and test together leaks the test set",
            )
        ],
    )


def r5_balance_train_only(form: StudyForm) -> RuleResult:
    """R5: balancing touches training data only.

    The form can only ask for one balancing method, and the compiler writes
    it as FEATS.balancing, which Nkululeko applies to the training data only
    (modelrunner.py: DataBalancer.balance_features on df_train and
    feats_train). EXP.balancing is never written (NEVER_WRITE). So this rule
    has nothing to correct; it exists so the guarantee has a name and a test.
    """
    return RuleResult(form)


def r6_twenty_seeds(form: StudyForm) -> RuleResult:
    """R6 / S4: final results use at least 20 seeds."""
    if form.evaluation.seeds >= MIN_SEEDS:
        return RuleResult(form)
    fixed = form.model_copy(deep=True)
    fixed.evaluation.seeds = MIN_SEEDS
    return RuleResult(
        fixed,
        [
            Divergence(
                "R6",
                f"seeds = {form.evaluation.seeds}",
                f"seeds = {MIN_SEEDS}",
                "a few seeds give an unreliable mean and a wide interval",
            )
        ],
    )


# --- Refusing rules: they report problems --------------------------------------


def r7_speaker_ids(form: StudyForm, tables: dict[str, pd.DataFrame]) -> RuleResult:
    """R7: every row needs a speaker ID; otherwise stop and ask, no fallback."""
    problems = []
    for name, table in tables.items():
        for problem in check_speaker_ids(table, form.data.speaker_column):
            problems.append(f"{name}: {problem} (R7: speaker IDs are required)")
    return RuleResult(form, problems=problems)


def _unsupported_requests(form: StudyForm) -> list[str]:
    """Requests that are valid in the form but that no compiler step supports yet."""
    problems = []
    if form.data.extra_datasets:
        problems.append("data.extra_datasets: combining datasets is not supported yet")
    if form.features.selection is not None:
        problems.append(
            "features.selection: in-fold top-k selection needs F10, "
            "which is not built yet"
        )
    if form.preprocessing.resample_hz is not None:
        problems.append(
            "preprocessing.resample_hz: resampling is a separate Nkululeko "
            "module (nkululeko.resample), not supported by the compiler yet"
        )
    if form.preprocessing.segment is not None:
        problems.append(
            "preprocessing.segment: segmenting is a separate Nkululeko "
            "module (nkululeko.segment), not supported by the compiler yet"
        )
    return problems


def r8_supported(form: StudyForm) -> RuleResult:
    """R8: unknown or unsupported options stop compilation, listed by name."""
    problems = []
    message = check_model_type(form.model.model_type)
    if message:
        problems.append(f"model.model_type: {message}")
    message = check_feature_types(repr(form.features.feature_types))
    if message:
        problems.append(f"features.feature_types: {message}")
    if form.features.scale is not None:
        message = check_scale(form.features.scale)
        if message:
            problems.append(f"features.scale: {message}")
    for name in form.model.model_params:
        if name.lower() in FORBIDDEN_MODEL_PARAMS:
            problems.append(
                f"model.model_params.{name}: not allowed (S2: Nkululeko's "
                "folds ignore speakers; random_seed is set by the compiler)"
            )
    problems += _unsupported_requests(form)
    return RuleResult(form, problems=[f"{p} (R8)" for p in problems])


def r9_power(n_test_speakers: int) -> list[str]:
    """R9: a small test set is flagged for the report, never refused."""
    if n_test_speakers >= MIN_TEST_SPEAKERS:
        return []
    return [
        f"under-powered: the test set has {n_test_speakers} speakers "
        f"(fewer than {MIN_TEST_SPEAKERS}); expect a wide interval (R9)"
    ]


# --- Putting them together -----------------------------------------------------

# The rules that need only the form, in the order they are applied.
FORM_RULES = (
    r1_speaker_split,
    r2_choose_on_validation,
    r3_mean_ci,
    r4_train_only_selection,
    r5_balance_train_only,
    r6_twenty_seeds,
    r8_supported,
)


def apply_rules(form: StudyForm) -> RuleResult:
    """Apply R1–R6 and R8 in order; each rule sees the previous rule's form."""
    result = RuleResult(form)
    for rule in FORM_RULES:
        step = rule(result.form)
        result.form = step.form
        result.divergences += step.divergences
        result.problems += step.problems
        result.notes += step.notes
    return result


def never_written(cfg: configparser.ConfigParser) -> list[str]:
    """Settings in a compiled INI that NEVER_WRITE forbids (empty list: none)."""
    found = []
    for section, pattern, value in NEVER_WRITE:
        if not cfg.has_section(section):
            continue
        for key in cfg[section]:
            if key in cfg.defaults() or not fnmatch.fnmatchcase(key, pattern):
                continue
            written = cfg[section][key].strip().strip("'\"")
            if value is None or written == value:
                found.append(f"[{section}] {key} = {written}")
    return found
