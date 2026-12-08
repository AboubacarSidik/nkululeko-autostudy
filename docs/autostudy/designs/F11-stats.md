# Design F11: metrics and statistics (`stats.py`)

Status: design for review (8 December 2026). No code yet.

## What and why

`stats.py` computes every number the paper reports, from prediction
files, with one piece of code for every arm and paper:
- accuracy, UAR, Youden's J, F1, MCC and ROC-AUC, plus the majority-class baseline;
- the t-interval over seeds (S4);
- a bootstrap that resamples speakers rather than rows;
- the permutation p-value for shuffled-label null runs (S5);
- the warning when predictions collapse to one class (S7).

It is pure functions on arrays and tables. It does no file input or
output and never calls Nkululeko, so it is easy to test with known
answers.

## Already in Nkululeko?

Partly.
- **Already there:**
  - UAR and accuracy inside the Reporter (`reporting/reporter.py`);
  - a bootstrap CI over **rows** (`evaluate_with_conf_int`, used by the Reporter).
- **Missing:**
  - MCC, ROC-AUC and Youden's J (no `matthews` or `roc_auc` anywhere);
  - the majority baseline and collapse warning;
  - a t-interval over seeds;
  - a speaker-level bootstrap;
  - a permutation p-value ("permutation" appears only as feature importance).
- **Why we don't reuse the Reporter:** it needs a Nkululeko experiment context, and we score from prediction files after the run.

We use scikit-learn's metric functions and `scipy.stats.t`, both already
installed with Nkululeko.

## Files

- `nkululeko/autostudy/stats.py` (new).
- `tests/autostudy/test_stats.py` (new).
- `docs/autostudy/explained/F11-stats.md` (new).

## Functions and classes

| Name | Inputs → output | What it does |
|---|---|---|
| `CI` (frozen dataclass) | `mean`, `sd`, `low`, `high`, `n`, `level` | One interval. `half_width` property. |
| `mean_ci(values, level=0.95) -> CI` | seed scores → CI | t-interval: `mean ± t(1-α/2, n-1) · sd/√n`, with `sd` using `ddof=1`. Raises `ValueError` for fewer than 2 values. (§5.3 interface.) |
| `binary_metrics(y, y_hat, scores=None, positive=None) -> dict` | truths, predictions, positive-class scores, positive label → metrics | `acc`, `uar` (macro recall), `j` (sensitivity + specificity − 1), `f1`, `mcc` and `auc`. F1 and AUC need `positive`; AUC also needs `scores` and both classes in `y`, otherwise it is `None`. Raises if there are more than 2 labels (Decision 2). (§5.3 interface, plus `positive`.) |
| `majority_baseline(y_test, train_majority) -> dict` | test truths, most frequent training label → metrics | The scores of always predicting `train_majority`: `acc` = its share in the test set, `uar = 0.5`, `j = 0`. |
| `collapse_warning(y_hat, labels, max_share=0.95) -> str \| None` | predictions → warning | **S7.** A warning naming the class when one predicted class covers at least `max_share` of the rows, or when a label is never predicted. |
| `speaker_bootstrap(preds, speaker_col, n=1000, metric="uar", truth_col="truth", pred_col="predictions", seed=0, level=0.95) -> CI` | one table of predictions → CI | Resamples **speakers** with replacement, keeps all rows of each drawn speaker, and recomputes the metric. The CI is the percentile interval. Used for a single run's test-set uncertainty; complements `mean_ci` over seeds. (§5.3 interface, plus keyword arguments.) |
| `permutation_p(observed, null) -> float` | real score, null scores → p | `(1 + #{null ≥ observed}) / (1 + len(null))`, the standard estimate that is never 0. Raises on an empty null. (§5.3 interface.) |
| `shuffle_labels(df, label_col, speaker_col, seed) -> pd.DataFrame` | training table → copy with shuffled labels | **S5.** Permutes the speaker → label mapping, so every speaker keeps one label and the class counts stay the same. Used by the compiler's `null` mode. |
| `null_summary(observed, null) -> dict` | → summary | `null_mean`, `null_sd`, `n_null` and `p`, for the report. |
| `under_powered(ci, max_half_width=0.10) -> bool` | CI → flag | **S8.** True when the CI half-width exceeds the threshold. |

About 180 lines of code.

## Tests (`tests/autostudy/test_stats.py`)

Known answers, computed by hand in the test comments:
- **`mean_ci`:** `[0.6, 0.7, 0.8]` gives mean 0.7, sd 0.1 and half-width `t(0.975, 2)·0.1/√3 = 0.2484`. One value raises. Identical values give a zero-width CI.
- **`binary_metrics`:**
  - a hand-made 2×2 example with known accuracy, UAR, J, F1 and MCC;
  - perfect predictions give 1, 1, 1, 1, 1;
  - all-one-class predictions give UAR 0.5, J 0 and MCC 0;
  - AUC equals scikit-learn's on the same input;
  - AUC is `None` without scores and `None` when `y` has one class;
  - three labels raise.
- **`majority_baseline`:** with 28 of 48 test rows "nodementia" (DementiaNet's test counts), acc = 0.583.
- **`collapse_warning`:** 100% one class warns; 96% warns; 60/40 does not; a never-predicted label warns.
- **`speaker_bootstrap`:**
  - perfect predictions give a CI of exactly [1, 1];
  - same seed, same CI;
  - every bootstrap sample contains whole speakers only (checked with a counting stub);
  - the CI widens when there are fewer speakers.
- **`permutation_p`:** `observed = 0.9` with null `[0.5] * 9` gives 0.1; observed below all nulls gives 1.0; an empty null raises.
- **`shuffle_labels`:**
  - class counts unchanged;
  - each speaker has one label;
  - same seed, same result; different seed, different result;
  - other columns unchanged;
  - the input table is unchanged.
- **Known-answer check (§5.6 a):** on synthetic data with labels independent of a feature, the null and real scores are close, and p is large.

## Size and branches

About 180 lines of code, so one branch: `feat/F11-stats`.

## Depends on

Nothing new; it uses scikit-learn, scipy and pandas only. That's why I
propose building it **before** F3b and F6.

## Decisions for abou

1. **Positive class.** F1 and AUC depend on which label is "positive" (UAR, J and MCC don't).
   - The form has no such field, and the label order differs between datasets: DementiaNet lists `[dementia, nodementia]`, DementiaBank lists `[control, dementia]`.
   - *Recommendation:* add a required field `data.positive_label` to the form, which must be one of `labels`. That's a small F1a change in this branch, and it updates the two example forms. No guessing from the label order.
2. **Multi-class studies.** *Recommendation:* binary only for now, since every paper study is binary. Raise a clear error otherwise; `acc` and `uar` for multi-class can come later.
3. **Collapse threshold.** *Recommendation:* warn at ≥ 95% of predictions in one class, plus any class never predicted. The plan only says "collapse to one class".
4. **Majority baseline.** *Recommendation:* take the majority class from the **training** labels. Using the test labels would mean peeking at the test set, and would make the baseline look better than a real "always predict the majority" model.
5. **Null permutation at speaker level.** *Recommendation:* permute the speaker → label mapping, not the rows. Shuffling rows would give one speaker several labels, making the null easier to beat than the real task and the p-value too optimistic.
6. **Speaker bootstrap CI.** *Recommendation:* percentile interval, 1000 resamples, seed 0. BCa is more exact but harder to explain and check.
7. **Interface additions.** `binary_metrics` gets `positive`, and `speaker_bootstrap` gets `metric`, `truth_col`, `pred_col`, `seed` and `level`, all keyword arguments with the defaults above. *Recommendation:* accept these as extensions of §5.3.

## Changes during build (9 December 2026)

- **`data.positive_label`** (Decision 1) is in its own commit:
  - the form field and its "must be one of the labels" rule;
  - the example form;
  - two new form tests;
  - one registry test that swaps in other labels now also sets `positive_label`;
  - a "Later change" section in `F1a-form.md`.

  Only one example form exists so far (`dementianet_form.yaml`). The DementiaBank example form comes with F3b and will include `positive_label: dementia`.
- **New helper `majority_label(train_labels)`.** It picks the most frequent training label, with ties going to the alphabetically first. `majority_baseline(y_test, train_majority, positive=None)` returns the full `binary_metrics` dict of the constant prediction (acc, uar = 0.5, j = 0, f1, mcc = 0), not only acc/uar/j, so the report can show the same columns for the model and the baseline.
- **`speaker_bootstrap` returns a `CI` whose `mean` is the metric on all rows** (the point estimate). `sd` is the spread of the bootstrap values, and `n` is the number of speakers. Bootstrap samples where the metric is undefined (None) are left out.
- **Speed.** `speaker_bootstrap` calls `binary_metrics` once per resample; with n = 1000 that is about 5 s per call. That's fine for a report, but the tests use n = 50–150 to stay fast.
- **Dependency.** `shuffle_labels` reuses `splits.speaker_labels`, so F11 imports `splits.py` (S1S4). It is stacked on S1S4 anyway.
