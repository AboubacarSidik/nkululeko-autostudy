"""The search space of the self-adjusting loop, and what one change is (F5a).

A **change** sets one form field to one value from the study's search
space. Nobody writes INI text: the compiler (F3) compiles the changed form
with all its rules, exactly as it compiles the first one.

``UNIVERSE`` lists every dimension the code knows, with every value it may
ever allow. A study picks a subset in ``form.search.search_space``
(dimension name -> values); ``load_space`` checks it against ``UNIVERSE``.

Values in the space are plain scalars, because that is what the form's
``search_space`` field holds. Two dimensions translate them into the form's
field value (``field_value``):
- ``features.feature_types``: the value ``"praat"`` means the list ``["praat"]``;
- ``features.scale``: the value ``"none"`` means ``null`` (no scaling).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from nkululeko.autostudy.form import StudyForm

Value = str | int | float | bool


@dataclass(frozen=True)
class Dimension:
    """One searchable form field and the values it may take.

    ``path`` is the field's place in the form, e.g.
    ``("model", "model_params", "C_val")``. ``applies_to_model`` names the
    model a parameter belongs to (None: applies to every form).
    """

    name: str
    path: tuple[str, ...]
    values: tuple[Value, ...]
    applies_to_model: str | None = None


def _param(model: str, key: str, values: tuple[Value, ...]) -> Dimension:
    """A model-parameter dimension, named '<model>.<key>'."""
    return Dimension(f"{model}.{key}", ("model", "model_params", key), values, model)


# Every dimension, in the fixed order the proposers and the tests use. The
# parameter keys are the ones Nkululeko's models read (model_svm.py,
# model_xgb.py, model_knn.py); all pass F4's key check.
UNIVERSE = (
    Dimension(
        "features.feature_types",
        ("features", "feature_types"),
        ("praat", "os", "wavlm-base-plus"),
    ),
    Dimension(
        "features.scale",
        ("features", "scale"),
        ("none", "standard", "robust", "speaker"),
    ),
    Dimension("balancing", ("balancing",), ("none", "ros", "smote")),
    Dimension("model.model_type", ("model", "model_type"), ("svm", "xgb", "knn")),
    _param("svm", "C_val", (0.1, 1, 10)),
    _param("svm", "kernel", ("rbf", "linear")),
    _param("xgb", "n_estimators", (100, 300)),
    _param("xgb", "max_depth", (3, 6)),
    _param("xgb", "learning_rate", (0.1, 0.3)),
    _param("knn", "K_val", (3, 5, 11)),
    _param("knn", "KNN_weights", ("uniform", "distance")),
)

# Plan dimensions that can't be searched yet, and why (design F5 §1). Written
# to search_space.yaml so that the report can say what wasn't searched.
NOT_AVAILABLE = {
    "features.selection.k": "feature selection is refused by R8 until F10 exists",
    "opensmile ComParE": "the form has no field for FEATS.set; os means eGeMAPSv02",
    "model mlp": (
        "the form can't set EXP.epochs, and Nkululeko picks the best epoch "
        "on the evaluation split (runmanager.py get_best_result)"
    ),
    "svm.gamma": "hard-coded to 'scale' in model_svm.py (PR-C)",
}

# The marker for a model parameter that the form doesn't set.
UNSET = "<unset>"


class SpaceError(Exception):
    """The study's search space is invalid. Lists every problem."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid search space:\n  " + "\n  ".join(problems))


class ChangeRefused(Exception):
    """A change can't be applied to a form; ``reason`` says why."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class SearchSpace:
    """A study's own space: a subset of UNIVERSE, in UNIVERSE order."""

    dimensions: tuple[Dimension, ...]

    def get(self, name: str) -> Dimension | None:
        """The dimension with this name, or None."""
        for dimension in self.dimensions:
            if dimension.name == name:
                return dimension
        return None


@dataclass(frozen=True)
class Change:
    """One field, one new value: the only thing a proposer may suggest."""

    dimension: str
    value: Value


@dataclass(frozen=True)
class Proposal:
    """What a proposer returns: a change and one sentence of rationale."""

    change: Change
    rationale: str


def same_value(a: object, b: object) -> bool:
    """Equal, but a bool never equals a number (in Python, True == 1)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


# --- The study's space ------------------------------------------------------------


def load_space(form: StudyForm) -> SearchSpace:
    """Read and check the study's space from ``form.search.search_space``.

    Raises SpaceError listing every unknown dimension, every value that
    UNIVERSE doesn't allow, every repeated value, and an empty space while
    the search is enabled (no silent default).
    """
    requested = form.search.search_space
    universe = {dimension.name: dimension for dimension in UNIVERSE}
    problems = []
    for name, values in requested.items():
        dimension = universe.get(name)
        if dimension is None:
            problems.append(f"{name}: unknown dimension")
            continue
        for value in values:
            if not any(same_value(value, allowed) for allowed in dimension.values):
                problems.append(
                    f"{name}: value {value!r} is not allowed "
                    f"(allowed: {list(dimension.values)})"
                )
        if len(values) != len({repr(value) for value in values}):
            problems.append(f"{name}: values must not repeat")
    if form.search.search_enabled and not requested:
        problems.append("the search is enabled but the search space is empty")
    if problems:
        raise SpaceError(problems)
    chosen = []
    for dimension in UNIVERSE:
        if dimension.name in requested:
            values = tuple(
                allowed
                for allowed in dimension.values
                if any(same_value(v, allowed) for v in requested[dimension.name])
            )
            chosen.append(
                Dimension(
                    dimension.name, dimension.path, values, dimension.applies_to_model
                )
            )
    return SearchSpace(tuple(chosen))


def save_space(space: SearchSpace, path: Path) -> None:
    """Write search_space.yaml: the effective space and what is not available."""
    data = {
        "dimensions": {d.name: list(d.values) for d in space.dimensions},
        "not_available": dict(NOT_AVAILABLE),
    }
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    Path(path).write_text(text, encoding="utf-8")


# --- Reading and changing a form ----------------------------------------------------


def field_value(dimension: Dimension, value: Value) -> object:
    """The form field's value for a space value (see the module docstring)."""
    if dimension.name == "features.feature_types":
        return [value]
    if dimension.name == "features.scale" and value == "none":
        return None
    return value


def current_value(form: StudyForm, dimension: Dimension) -> object:
    """The form's present value of a dimension's field (UNSET if a parameter is missing)."""
    data = form.model_dump(mode="python")
    for part in dimension.path[:-1]:
        data = data[part]
    return data.get(dimension.path[-1], UNSET)


def applies(form: StudyForm, dimension: Dimension) -> bool:
    """True if the dimension can change this form (e.g. svm.C_val needs svm)."""
    model = dimension.applies_to_model
    return model is None or form.model.model_type == model


def is_no_op(form: StudyForm, dimension: Dimension, value: Value) -> bool:
    """True if the form already has this value."""
    return same_value(current_value(form, dimension), field_value(dimension, value))


def apply_change(
    form: StudyForm, change: Change, space: SearchSpace
) -> tuple[StudyForm, list[str]]:
    """Return a new form with one field changed, and its declared side effects.

    Checks in order: the dimension is in the space; the value is allowed;
    the dimension applies to this form; the value differs from the current
    one. Raises ChangeRefused otherwise. The given form is not changed.

    Two changes make other fields meaningless, so they are reset and the
    reset is returned as a side effect, never done silently:
    - a new model type resets ``model.model_params`` to {} (they belonged to
      the old model);
    - a new feature type resets ``features.feature_subset`` to null (the
      names belonged to the old feature type).
    """
    dimension = space.get(change.dimension)
    if dimension is None:
        raise ChangeRefused(f"{change.dimension}: not in this study's search space")
    if not any(same_value(change.value, allowed) for allowed in dimension.values):
        raise ChangeRefused(
            f"{change.dimension}: value {change.value!r} is not in the search space"
        )
    if not applies(form, dimension):
        raise ChangeRefused(
            f"{change.dimension}: applies to model {dimension.applies_to_model}, "
            f"not {form.model.model_type}"
        )
    if is_no_op(form, dimension, change.value):
        raise ChangeRefused(f"{change.dimension}: already {change.value!r}")

    # Work on a plain dict copy, then validate it again as a whole form.
    data = form.model_dump(mode="python")
    side_effects = []
    if dimension.name == "model.model_type" and data["model"]["model_params"]:
        side_effects.append(
            f"model.model_params reset to {{}} (were {data['model']['model_params']})"
        )
        data["model"]["model_params"] = {}
    if (
        dimension.name == "features.feature_types"
        and data["features"]["feature_subset"] is not None
    ):
        side_effects.append(
            "features.feature_subset reset to null "
            f"(was {data['features']['feature_subset']})"
        )
        data["features"]["feature_subset"] = None
    target = data
    for part in dimension.path[:-1]:
        target = target[part]
    target[dimension.path[-1]] = field_value(dimension, change.value)
    return StudyForm.model_validate(data), side_effects


def neighbours(form: StudyForm, space: SearchSpace) -> list[Change]:
    """Every change that apply_change accepts for this form, in space order."""
    changes = []
    for dimension in space.dimensions:
        if not applies(form, dimension):
            continue
        for value in dimension.values:
            if not is_no_op(form, dimension, value):
                changes.append(Change(dimension.name, value))
    return changes


def form_key(form: StudyForm) -> str:
    """SHA-256 of the experiment settings: the form without ``study`` and ``search``.

    Two forms with the same key compile to the same experiment, so the loop
    never runs a configuration twice.
    """
    data = form.model_dump(mode="json", exclude={"study", "search"})
    text = json.dumps(data, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
