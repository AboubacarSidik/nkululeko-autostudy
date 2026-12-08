"""Tests for nkululeko/autostudy/stats.py (F11 metrics, S4/S5/S7/S8 statistics).

Expected values are worked out by hand in the comments.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from nkululeko.autostudy import stats
from nkululeko.autostudy.stats import (
    CI,
    binary_metrics,
    collapse_warning,
    majority_baseline,
    majority_label,
    mean_ci,
    null_summary,
    permutation_p,
    shuffle_labels,
    speaker_bootstrap,
    under_powered,
)

# --- mean_ci (S4) --------------------------------------------------------------


def test_mean_ci_known_values():
    # mean 0.7, sd 0.1 (ddof=1), t(0.975, df=2) = 4.302653
    # half-width = 4.302653 * 0.1 / sqrt(3) = 0.248414
    ci = mean_ci([0.6, 0.7, 0.8])
    assert ci.mean == pytest.approx(0.7)
    assert ci.sd == pytest.approx(0.1)
    assert ci.half_width == pytest.approx(0.248414, abs=1e-6)
    assert (ci.n, ci.level) == (3, 0.95)


def test_mean_ci_edge_cases():
    with pytest.raises(ValueError, match="at least 2"):
        mean_ci([0.7])
    ci = mean_ci([0.5, 0.5, 0.5])
    assert ci.low == ci.high == 0.5


# --- binary_metrics (F11) -----------------------------------------------------


def test_binary_metrics_hand_example():
    # 4 "d" and 6 "h". Predictions: 3 of 4 "d" right, 4 of 6 "h" right.
    y = ["d"] * 4 + ["h"] * 6
    y_hat = ["d", "d", "d", "h"] + ["h"] * 4 + ["d", "d"]
    m = binary_metrics(y, y_hat, positive="d")
    # acc = 7/10; recall d = 3/4, recall h = 4/6; uar = (0.75 + 0.6667) / 2
    assert m["acc"] == pytest.approx(0.7)
    assert m["uar"] == pytest.approx((0.75 + 4 / 6) / 2)
    # J = 0.75 + 0.6667 - 1 = 2 * uar - 1
    assert m["j"] == pytest.approx(2 * m["uar"] - 1)
    # precision d = 3/5, recall d = 3/4, F1 = 2 * 0.6 * 0.75 / 1.35 = 0.6667
    assert m["f1"] == pytest.approx(2 / 3)
    # MCC = (TP*TN - FP*FN) / sqrt(...) = (3*4 - 2*1) / sqrt(5*5*4*6) = 10/sqrt(600)
    assert m["mcc"] == pytest.approx(10 / np.sqrt(600))
    assert m["auc"] is None  # no scores given


def test_binary_metrics_perfect_and_collapsed():
    y = ["a", "a", "b", "b"]
    perfect = binary_metrics(y, y, positive="a")
    assert [perfect[k] for k in ("acc", "uar", "j", "f1", "mcc")] == [1, 1, 1, 1, 1]
    collapsed = binary_metrics(y, ["a"] * 4, positive="a")
    assert collapsed["uar"] == 0.5
    assert collapsed["j"] == 0
    assert collapsed["mcc"] == 0


def test_binary_metrics_auc():
    y = ["a", "a", "b", "b", "a"]
    scores = [0.9, 0.4, 0.35, 0.1, 0.8]
    m = binary_metrics(y, ["a", "b", "b", "b", "a"], scores, positive="a")
    assert m["auc"] == pytest.approx(roc_auc_score([1, 1, 0, 0, 1], scores))
    assert binary_metrics(y, y, scores)["auc"] is None  # no positive given
    one_class = binary_metrics(["a", "a"], ["a", "b"], [0.9, 0.1], positive="a")
    assert one_class["auc"] is None and one_class["j"] is None


def test_binary_metrics_refuses_three_labels():
    with pytest.raises(ValueError, match="2 labels at most"):
        binary_metrics(["a", "b", "c"], ["a", "b", "c"])


# --- Majority baseline and collapse (S7) --------------------------------------


def test_majority_baseline_dementianet_counts():
    # DementiaNet test set: 28 "nodementia", 20 "dementia" -> acc = 28/48 = 0.583
    y_test = ["nodementia"] * 28 + ["dementia"] * 20
    m = majority_baseline(y_test, "nodementia", positive="dementia")
    assert m["acc"] == pytest.approx(28 / 48)
    assert (m["uar"], m["j"], m["f1"]) == (0.5, 0, 0)


def test_majority_label_ties_go_alphabetically():
    assert majority_label(["b", "b", "a"]) == "b"
    assert majority_label(["b", "a"]) == "a"


@pytest.mark.parametrize(
    "y_hat, expected",
    [
        (["a"] * 10, "100% of 10 predictions are 'a'"),
        (["a"] * 96 + ["b"] * 4, "96% of 100 predictions are 'a'"),
        (["a"] * 60 + ["b"] * 40, None),
    ],
)
def test_collapse_warning(y_hat, expected):
    warning = collapse_warning(y_hat, ["a", "b"])
    if expected is None:
        assert warning is None
    else:
        assert expected in warning


def test_collapse_warning_never_predicted_label():
    warning = collapse_warning(["a", "b", "a", "b"], ["a", "b", "c"])
    assert "['c'] never predicted" in warning


# --- speaker_bootstrap --------------------------------------------------------


def predictions(rows_per_speaker: dict[str, int], correct: bool = True):
    """A predictions table; speaker i has the given number of rows."""
    rows = []
    for i, (speaker, n) in enumerate(rows_per_speaker.items()):
        label = "a" if i % 2 == 0 else "b"
        wrong = "b" if label == "a" else "a"
        for _ in range(n):
            rows.append(
                {
                    "speaker": speaker,
                    "truth": label,
                    "predictions": label if correct else wrong,
                }
            )
    return pd.DataFrame(rows)


def test_speaker_bootstrap_perfect_predictions():
    preds = predictions({f"s{i}": 2 for i in range(10)})
    ci = speaker_bootstrap(preds, "speaker", n=50)
    assert (ci.mean, ci.low, ci.high, ci.n) == (1.0, 1.0, 1.0, 10)


def test_speaker_bootstrap_is_seeded():
    preds = predictions({f"s{i}": 3 for i in range(12)})
    preds.loc[[0, 5, 9, 14], "predictions"] = "b"
    first = speaker_bootstrap(preds, "speaker", n=60, seed=1)
    again = speaker_bootstrap(preds, "speaker", n=60, seed=1)
    other = speaker_bootstrap(preds, "speaker", n=60, seed=2)
    assert first == again
    assert first != other


def test_speaker_bootstrap_draws_whole_speakers(monkeypatch):
    """Every bootstrap sample holds all rows of each drawn speaker, or none."""
    sizes = {"s0": 1, "s1": 2, "s2": 4, "s3": 8}
    preds = predictions(sizes)
    seen = []

    def stub(y, y_hat, scores=None, positive=None):
        seen.append(list(y))
        return {"uar": 0.5}

    monkeypatch.setattr(stats, "binary_metrics", stub)
    # truth_col = the speaker column, so the stub sees which speakers were drawn
    speaker_bootstrap(preds, "speaker", n=50, truth_col="speaker")
    for sample in seen:
        counts = pd.Series(sample).value_counts()
        for speaker, count in counts.items():
            assert count % sizes[speaker] == 0


def test_speaker_bootstrap_widens_with_fewer_speakers():
    def noisy(n_speakers):
        preds = predictions({f"s{i}": 2 for i in range(n_speakers)})
        wrong = preds.speaker.isin([f"s{i}" for i in range(0, n_speakers, 4)])
        preds.loc[wrong, "predictions"] = preds.loc[wrong, "truth"].map(
            {"a": "b", "b": "a"}
        )
        return speaker_bootstrap(preds, "speaker", n=150)

    assert noisy(8).half_width > noisy(80).half_width


# --- Null runs (S5) -----------------------------------------------------------


def test_permutation_p():
    assert permutation_p(0.9, [0.5] * 9) == pytest.approx(0.1)  # (1 + 0) / 10
    assert permutation_p(0.1, [0.5] * 9) == 1.0  # (1 + 9) / 10
    assert permutation_p(0.5, [0.5, 0.4]) == pytest.approx(2 / 3)  # ties count
    with pytest.raises(ValueError):
        permutation_p(0.5, [])


def test_shuffle_labels_keeps_speakers_and_counts():
    df = pd.DataFrame(
        {
            "file": [f"f{i}" for i in range(12)],
            "speaker": [f"s{i // 2}" for i in range(12)],
            "label": ["a"] * 4 + ["b"] * 8,
        }
    )
    original = df.copy()
    shuffled = shuffle_labels(df, "label", "speaker", seed=0)
    pd.testing.assert_frame_equal(df, original)  # input unchanged
    assert (shuffled.groupby("speaker")["label"].nunique() == 1).all()
    assert shuffled["label"].value_counts().to_dict() == {"b": 8, "a": 4}
    assert shuffled["file"].tolist() == df["file"].tolist()
    again = shuffle_labels(df, "label", "speaker", seed=0)
    pd.testing.assert_frame_equal(shuffled, again)
    others = [shuffle_labels(df, "label", "speaker", seed=s) for s in range(1, 6)]
    assert any(not o["label"].equals(shuffled["label"]) for o in others)


def test_null_summary():
    summary = null_summary(0.8, [0.5, 0.6, 0.4])
    assert summary["null_mean"] == pytest.approx(0.5)
    assert summary["null_sd"] == pytest.approx(0.1)
    assert summary["n_null"] == 3
    assert summary["p"] == pytest.approx(0.25)


def test_known_answer_no_signal_gives_large_p():
    """Labels independent of the features: real and null scores look alike."""
    rng = np.random.default_rng(0)
    n_speakers, per = 60, 4
    speaker = np.repeat([f"s{i}" for i in range(n_speakers)], per)
    label = np.repeat(rng.permutation(["a", "b"] * (n_speakers // 2)), per)
    df = pd.DataFrame({"speaker": speaker, "label": label})
    df["x"] = rng.normal(size=len(df))  # carries no information about the label
    in_train = df.speaker.isin([f"s{i}" for i in range(40)])  # 40 train, 20 test
    train, test = df[in_train], df[~in_train]

    def score(train_table):
        model = LogisticRegression().fit(train_table[["x"]], train_table["label"])
        return binary_metrics(test["label"], model.predict(test[["x"]]))["uar"]

    observed = score(train)
    null = [score(shuffle_labels(train, "label", "speaker", s)) for s in range(10)]
    assert permutation_p(observed, null) > 0.05


# --- Power flag (S8) ----------------------------------------------------------


def test_under_powered():
    assert under_powered(CI(0.7, 0.1, 0.55, 0.85, 20, 0.95))  # half-width 0.15
    assert not under_powered(CI(0.7, 0.05, 0.65, 0.75, 20, 0.95))  # 0.05
