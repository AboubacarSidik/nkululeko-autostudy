# F11: metrics and statistics (`stats.py`)

## What it does, in plain words

`stats.py` computes every number the report and the paper show, from
predictions, with one piece of code for every study. That covers:
- the metrics: accuracy, UAR, Youden's J, F1, MCC and ROC-AUC;
- the majority-class baseline;
- a warning when the model predicts nearly one class only (S7);
- the mean and 95% interval over seeds (S4);
- an interval that resamples speakers;
- the shuffled-label null test (S5);
- the "under-powered" flag (S8).

The functions are pure: numbers and tables in, numbers out. They read no
files and never call Nkululeko. The runner (F6) uses them on each run's
prediction file; the report (F7) on the collected results.

## Files

- `nkululeko/autostudy/stats.py`: everything listed above.
- `tests/autostudy/test_stats.py`: 21 tests with hand-computed answers.
- `nkululeko/autostudy/form.py`, `examples/autostudy/dementianet_form.yaml`: the new required field `data.positive_label` (own commit).
- `tests/autostudy/test_form.py`, `tests/autostudy/test_registry.py`, `docs/autostudy/explained/F1a-form.md`: updated for that field.

## How it works, function by function

### The metrics: `binary_metrics(y, y_hat, scores=None, positive=None)`

`y` holds the true labels, `y_hat` the predicted ones. `scores` holds the
model's probability for the positive class (only AUC needs it), and
`positive` is the positive class from the form.

```python
true_classes = sorted(set(y))
recalls = recall_score(y, y_hat, labels=true_classes, average=None)
both = len(true_classes) == 2
metrics = {
    "acc": float(accuracy_score(y, y_hat)),
    "uar": float(np.mean(recalls)),
    "j": float(recalls.sum() - 1) if both else None,
    ...
```

- **Recall** of a class is the share of its rows the model got right. `average=None` returns one recall per class.
- **UAR** (unweighted average recall) is the mean of those recalls. Unlike accuracy, it does not reward a model for simply predicting the bigger class.
- **Youden's J** is sensitivity + specificity − 1. In a binary task these are the two class recalls, so `J = recalls.sum() - 1 = 2·UAR − 1`. A useless model has J = 0, a perfect one J = 1.
- **MCC** (Matthews correlation coefficient) correlates predictions with truth: 0 means no better than chance, 1 perfect.
- **F1** and **ROC-AUC** depend on which class is "positive", hence the required form field (below). AUC also needs the scores and both classes in `y`. Whatever can't be computed is `None`, never a made-up number.
- More than two labels raise `ValueError`; every paper study is binary (Decision 2).

### Why the form now has `data.positive_label`

UAR, J and MCC give the same value whichever class is called positive;
F1 and AUC do not. The label lists don't say which one is meant:
DementiaNet lists `[dementia, nodementia]`, DementiaBank
`[control, dementia]`. So the form has a new required field
`positive_label`, which must be one of `labels`. The example form says
`dementia`.

### The baseline and the collapse warning (S7)

- **`majority_label(train_labels)`** returns the most frequent training label (ties: alphabetically first).
- **`majority_baseline(y_test, train_majority, positive)`** returns the metrics of always predicting that label. On DementiaNet's test set (28 nodementia, 20 dementia) that gives accuracy 28/48 = 0.583 with UAR 0.5. A model with accuracy 0.6 is therefore barely better than doing nothing.

  The majority class comes from the training labels on purpose: taking it from the test labels would peek at the test set.
- **`collapse_warning(y_hat, labels, max_share=0.95)`** warns when one class gets at least 95% of the predictions, or when a label is never predicted. Such a model has learned little, whatever its accuracy says.

### Intervals

What the interval covers depends on the model. For xgb and svm the 20 seeds vary the speaker split only; Nkululeko fixes the model seed at 42. So for these two
models, the interval measures how much the result depends on which
speakers land in train and dev, not on the model's own randomness.

**`mean_ci(values, level=0.95)`** is the S4 interval over the 20 seeds:

```python
sd = float(values.std(ddof=1))
t = float(scipy_stats.t.ppf(1 - (1 - level) / 2, n - 1))
half = t * sd / np.sqrt(n)
```

- `ddof=1` gives the sample standard deviation (divide by n − 1).
- `t.ppf(0.975, n - 1)` is the t-distribution value that leaves 2.5% in each tail. With few values it is larger than the normal 1.96, so the interval honestly widens.
- The result is a frozen `CI` with `mean`, `sd`, `low`, `high`, `n`, `level` and a `half_width` property.

**`speaker_bootstrap(preds, speaker_col, n=1000, metric="uar", ...)`**
gives an interval for one set of predictions. It draws speakers (not
rows) with replacement, keeps all rows of every drawn speaker, and
recomputes the metric 1000 times:

```python
rows_of = preds.groupby(speaker_col).indices
...
drawn = rng.choice(len(speakers), size=len(speakers), replace=True)
rows = np.concatenate([rows_of[speakers[i]] for i in drawn])
```

- `groupby(...).indices` maps each speaker to the positions of their rows.
- `rng.choice(..., replace=True)` may draw a speaker twice and another not at all; that is what a bootstrap does.

Why speakers: rows of one person are alike, so resampling rows would
pretend we had more independent evidence than we do, and the interval
would be too narrow. The interval is the 2.5% and 97.5% quantiles of the
bootstrap values. `mean` is the metric on all rows; `n` is the number of
speakers.

### Null runs (S5)

**`shuffle_labels(df, label_col, speaker_col, seed)`** returns a copy of
a training table in which the speakers' labels are shuffled:

```python
labels = speaker_labels(df, speaker_col, label_col)
shuffled = np.random.default_rng(seed).permutation(labels.to_numpy())
mapping = dict(zip(labels.index, shuffled))
out[label_col] = out[speaker_col].map(mapping)
```

The mapping from speaker to label is shuffled, not the rows. Every
speaker still has one label, and the number of speakers per class stays
the same. Shuffling rows would give one person several labels, which is
a different, easier task, so the null would be too easy to beat and the
p-value too optimistic (Decision 5). The compiler (F3b) trains "null"
models on such tables.

**`permutation_p(observed, null)`** returns
`(1 + #null ≥ observed) / (1 + #null)`. With 10 null runs that all score
below the real model, p = 1/11 ≈ 0.09. The +1 counts the real result as
one possible outcome, so p is never 0. **`null_summary`** bundles the
null mean, SD, count and p for the report.

### Power (S8)

**`under_powered(ci, max_half_width=0.10)`** is `True` when the interval
is wider than ±0.10. The report prints it next to the number of test
speakers.

## Python ideas used

- **`@dataclass(frozen=True)` with `@property`.** `CI` stores six numbers; `half_width` is computed from two of them each time you read it, like a field that can't get out of date.
- **NumPy random generators.** `np.random.default_rng(seed)` makes a private random generator. Unlike the global `random` module, two calls with the same seed always give the same numbers, whatever else the program does.
- **`monkeypatch` (pytest).** One test temporarily replaces `stats.binary_metrics` with a stub that records its input, to check that bootstrap samples contain whole speakers. pytest restores the original afterwards.
- **`pytest.approx`** compares floating-point numbers with a small tolerance, because `0.1 + 0.2` is not exactly `0.3` in binary.

## Design choices

- **scikit-learn and scipy for the formulas.** Both are already Nkululeko dependencies, and their implementations are well checked. Our code only chooses and combines them.
- **No reuse of Nkululeko's Reporter.** It needs a running experiment's context; we score from files afterwards. Its bootstrap resamples rows, not speakers.
- **Binary only** (Decision 2), **95% collapse threshold** (Decision 3), **majority from training labels** (Decision 4), **speaker-level shuffling** (Decision 5), **percentile bootstrap with 1000 resamples** (Decision 6).

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_stats.py -v
```

Expected: `21 passed`, in about 10 seconds; the bootstrap tests are the
slow ones.

A small example in Python:

```bash
python -c "
from nkululeko.autostudy.stats import binary_metrics, mean_ci, permutation_p
print(binary_metrics(['d','d','h','h'], ['d','h','h','h'], [0.9,0.4,0.3,0.1], positive='d'))
print(mean_ci([0.6, 0.7, 0.8]))
print(permutation_p(0.9, [0.5, 0.6, 0.55]))
"
```

- **First line:** one of two `d` rows is right and both `h` rows are right. Expect acc 0.75, uar 0.75, j 0.5, f1 0.667, auc 1.0. AUC is 1.0 because every `d` scored above every `h`, even though one `d` fell under the 0.5 decision line.
- **Second line:** `CI(mean=0.7, sd=0.1, low≈0.45, high≈0.95, n=3, level=0.95)`.
- **Third line:** 0.25, because none of the 3 null scores reaches 0.9, so p = 1/4.

## What the tests check

- `mean_ci`: hand-computed half-width 0.2484 for `[0.6, 0.7, 0.8]`; one value raises; identical values give zero width.
- `binary_metrics`:
  - a 10-row hand example (acc 0.7, UAR, J = 2·UAR − 1, F1 2/3, MCC 10/√600);
  - perfect predictions give all 1s;
  - one-class predictions give UAR 0.5, J 0 and MCC 0;
  - AUC equals scikit-learn's, and is `None` without `positive` or with one class;
  - three labels raise.
- Baseline: DementiaNet's test counts give accuracy 28/48 and UAR 0.5. Ties in `majority_label` go alphabetically.
- Collapse: 100% and 96% warn, 60/40 does not, and a never-predicted label warns.
- `speaker_bootstrap`:
  - perfect predictions give [1, 1];
  - the same seed gives the same CI, another seed another;
  - samples contain whole speakers only (stub test);
  - fewer speakers give a wider interval.
- Null: `permutation_p` hand values (0.1, 1.0, ties count, empty raises); `shuffle_labels` keeps one label per speaker and the class counts, leaves the input unchanged, and is seeded; `null_summary`.
- **Known answer (§5.6 a):** features with no information about the label give a large p-value (> 0.05) against 10 shuffled-label nulls.
- `under_powered`: half-width 0.15 is flagged, 0.05 is not.
- **Not tested yet:** reading real Nkululeko prediction files. That comes with the runner (F6).

## Open questions

1. `speaker_bootstrap` with 1000 resamples takes about 5 s per call. That's fine for a report. If the report ever needs it per attempt, a faster UAR-only path would help.
