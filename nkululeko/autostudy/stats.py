"""Metrics and statistics for autostudy reports (F11, S4, S5, S7, S8).

Every number the paper reports is computed here, from predictions, by the
same code for every study:

- ``binary_metrics``: accuracy, UAR, Youden's J, F1, MCC and ROC-AUC;
- ``majority_baseline`` and ``collapse_warning`` (S7);
- ``mean_ci``: mean and t-interval over seeds (S4);
- ``speaker_bootstrap``: a confidence interval that resamples speakers;
- ``shuffle_labels``, ``permutation_p``, ``null_summary``: shuffled-label
  null runs (S5);
- ``under_powered`` (S8).

All functions are pure: they read no files and never call Nkululeko.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)

from nkululeko.autostudy.splits import speaker_labels


@dataclass(frozen=True)
class CI:
    """A confidence interval: the estimate, its spread and its bounds."""

    mean: float
    sd: float
    low: float
    high: float
    n: int
    level: float

    @property
    def half_width(self) -> float:
        """Half the width of the interval, (high - low) / 2."""
        return (self.high - self.low) / 2


def mean_ci(values, level: float = 0.95) -> CI:
    """Mean over seeds with a t-interval: mean ± t(1 - α/2, n - 1) · sd / √n.

    ``sd`` is the sample standard deviation (ddof=1). Needs at least 2 values.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError(f"a t-interval needs at least 2 values, got {n}")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    t = float(scipy_stats.t.ppf(1 - (1 - level) / 2, n - 1))
    half = float(t * sd / np.sqrt(n))
    return CI(mean, sd, mean - half, mean + half, n, level)


def binary_metrics(y, y_hat, scores=None, positive: str | None = None) -> dict:
    """Metrics of one set of binary predictions.

    Args:
        y: true labels.
        y_hat: predicted labels.
        scores: the model's probability (or score) for the positive class,
            one per row; needed for ROC-AUC.
        positive: the positive class (form field data.positive_label);
            needed for F1 and ROC-AUC.

    Returns acc, uar (mean recall over the true classes), j (Youden's J:
    sensitivity + specificity - 1), f1, mcc and auc. A metric that cannot be
    computed is None: f1 and auc without ``positive``, auc without
    ``scores``, and j and auc when ``y`` holds only one class.
    """
    y = np.asarray(y)
    y_hat = np.asarray(y_hat)
    found = sorted(set(y) | set(y_hat))
    if len(found) > 2:
        raise ValueError(f"binary_metrics needs 2 labels at most, got {found}")
    true_classes = sorted(set(y))
    recalls = recall_score(y, y_hat, labels=true_classes, average=None)
    both = len(true_classes) == 2
    metrics = {
        "acc": float(accuracy_score(y, y_hat)),
        "uar": float(np.mean(recalls)),
        "j": float(recalls.sum() - 1) if both else None,
        "f1": None,
        "mcc": float(matthews_corrcoef(y, y_hat)),
        "auc": None,
    }
    if positive is not None:
        is_pos = y == positive
        metrics["f1"] = float(f1_score(is_pos, y_hat == positive, zero_division=0))
        if scores is not None and both:
            metrics["auc"] = float(roc_auc_score(is_pos, np.asarray(scores)))
    return metrics


def majority_label(train_labels) -> str:
    """The most frequent training label (ties: alphabetically first)."""
    counts = pd.Series(train_labels).value_counts()
    top = counts[counts == counts.max()]
    return sorted(top.index)[0]


def majority_baseline(y_test, train_majority: str, positive: str | None = None):
    """Metrics of always predicting the training set's majority class.

    The majority class comes from the training labels: taking it from the
    test labels would peek at the test set.
    """
    constant = [train_majority] * len(y_test)
    return binary_metrics(y_test, constant, positive=positive)


def collapse_warning(y_hat, labels, max_share: float = 0.95) -> str | None:
    """S7: a warning when predictions collapse onto one class, else None.

    Warns when one class gets at least ``max_share`` of the predictions, or
    when a label is never predicted.
    """
    counts = pd.Series(y_hat).value_counts()
    top_label, top_count = counts.index[0], int(counts.iloc[0])
    share = top_count / len(y_hat)
    if share >= max_share:
        return (
            f"predictions collapse: {share:.0%} of {len(y_hat)} predictions "
            f"are '{top_label}'"
        )
    never = sorted(set(labels) - set(counts.index))
    if never:
        return f"predictions collapse: label(s) {never} never predicted"
    return None


def speaker_bootstrap(
    preds: pd.DataFrame,
    speaker_col: str,
    n: int = 1000,
    metric: str = "uar",
    truth_col: str = "truth",
    pred_col: str = "predictions",
    seed: int = 0,
    level: float = 0.95,
) -> CI:
    """A percentile confidence interval that resamples speakers, not rows.

    Draws as many speakers as there are, with replacement, keeps all rows of
    every drawn speaker, and computes the metric; repeated n times. Rows of
    one speaker are not independent, so resampling rows would make the
    interval too narrow.

    The CI's ``mean`` is the metric on all rows, ``sd`` the spread of the
    bootstrap values, and ``n`` the number of speakers. Bootstrap samples
    where the metric cannot be computed (None) are left out.
    """
    rng = np.random.default_rng(seed)
    rows_of = preds.groupby(speaker_col).indices  # speaker -> row positions
    speakers = sorted(rows_of)
    truth = preds[truth_col].to_numpy()
    predicted = preds[pred_col].to_numpy()
    values = []
    for _ in range(n):
        drawn = rng.choice(len(speakers), size=len(speakers), replace=True)
        rows = np.concatenate([rows_of[speakers[i]] for i in drawn])
        value = binary_metrics(truth[rows], predicted[rows])[metric]
        if value is not None:
            values.append(value)
    if not values:
        raise ValueError(f"'{metric}' could not be computed on any bootstrap sample")
    alpha = (1 - level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    point = binary_metrics(truth, predicted)[metric]
    return CI(
        float(point), float(np.std(values, ddof=1)), float(low), float(high),
        len(speakers), level,
    )  # fmt: skip


def permutation_p(observed: float, null: list[float]) -> float:
    """S5: p-value of a score against shuffled-label null scores.

    (1 + number of null scores >= observed) / (1 + number of null scores).
    The +1 counts the observed result as one of the possible outcomes, so p
    is never 0.
    """
    if len(null) == 0:
        raise ValueError("permutation_p needs at least one null score")
    at_least = sum(1 for value in null if value >= observed)
    return (1 + at_least) / (1 + len(null))


def shuffle_labels(
    df: pd.DataFrame, label_col: str, speaker_col: str, seed: int
) -> pd.DataFrame:
    """S5: a copy of a training table with the speakers' labels shuffled.

    Permutes the speaker -> label mapping, so every speaker keeps one label
    and the number of speakers per class stays the same. Shuffling rows
    instead would give one speaker several labels, which makes the null
    task easier to beat than the real one.
    """
    labels = speaker_labels(df, speaker_col, label_col)
    shuffled = np.random.default_rng(seed).permutation(labels.to_numpy())
    mapping = dict(zip(labels.index, shuffled))
    out = df.copy()
    out[label_col] = out[speaker_col].map(mapping)
    return out


def null_summary(observed: float, null: list[float]) -> dict:
    """Mean and spread of the null scores, and the permutation p-value."""
    null_values = np.asarray(null, dtype=float)
    return {
        "observed": float(observed),
        "null_mean": float(null_values.mean()),
        "null_sd": float(null_values.std(ddof=1)) if len(null_values) > 1 else 0.0,
        "n_null": len(null_values),
        "p": permutation_p(observed, list(null_values)),
    }


def under_powered(ci: CI, max_half_width: float = 0.10) -> bool:
    """S8: True when the interval is wider than ±max_half_width."""
    return ci.half_width > max_half_width
