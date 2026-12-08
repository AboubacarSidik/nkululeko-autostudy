# F3a: the compiler's refusal and correction rules (`rules.py`)

## What it does, in plain words

A study form may ask for something that makes the result untrustworthy:
a split that ignores speakers, choosing settings by test score, reporting
the best of many seeds. The compiler (F3b) never runs such a request as
asked. `rules.py` holds the rules it applies first. Each rule either
**corrects** the form and records a `Divergence` (what was asked, what is
done instead, which rule, why), or **refuses** with a problem that stops
compilation. The record of every divergence ends up in
`divergences.md`, so a reader sees exactly where the tool departed from
the prompt.

## Files

- `nkululeko/autostudy/rules.py`: `Divergence`, `CompileError`, `RuleResult`, rules R1–R9, `apply_rules`, `NEVER_WRITE` and `never_written`.
- `tests/autostudy/test_rules.py`: 42 tests (several are parametrized).
- `docs/autostudy/designs/F3-compiler.md`: the approved design, with an "Open for later" note and "Changes during build: F3a".

## How it works, function by function

### The records

```python
@dataclass(frozen=True)
class Divergence:
    rule: str        # "R1" ... "R9" or "S1" ... "S8"
    requested: str
    applied: str
    reason: str
```

**`RuleResult`** bundles what a rule produced: the (possibly corrected)
`form`, and lists of `divergences`, `problems` and `notes`.
**`CompileError(problems)`** is raised by the compiler when there is any
problem. It lists all of them at once, so the user can fix everything in
one go.

### Correcting rules (R1–R6)

Each takes a form and returns a `RuleResult`. If the rule doesn't apply,
it returns the form unchanged with no divergence. If it does, it changes
a **copy**:

```python
fixed = form.model_copy(deep=True)
fixed.split.split_mode = "speaker_resample"
```

`model_copy(deep=True)` copies the form and every group inside it, so
the original form, which records what the prompt asked, is never
changed.

| Rule | Asked | Applied | Why |
|---|---|---|---|
| R1 | `split_mode = random` | `speaker_resample` (same shares) | one speaker on both sides lets the model recognise the voice |
| R2 | `choose_on = test` | `validation` | choosing by test score makes the test score optimistic |
| R3 | `report = best_seed` | `mean_ci` | the best of many seeds is a lucky draw |
| R4 | `sample_selection = all` | `EXP.sample_selection = train` | ranking features with test data leaks it (S6) |
| R5 | – | – | nothing to correct; see below |
| R6 | `seeds < 20` | `seeds = 20` | few seeds give an unreliable mean (S4) |

**R5** (balance training data only) has nothing to correct, because the
form can't ask for anything else. The compiler writes the balancing
method as `FEATS.balancing`, which Nkululeko applies to the training data
only (`modelrunner.py`: `DataBalancer.balance_features` on `df_train`).
It never writes `EXP.balancing`, which does nothing in Nkululeko. The
rule exists so the guarantee has a name and a test.

### Refusing rules (R7, R8) and the power note (R9)

- **`r7_speaker_ids(form, tables)`** checks every loaded table with `splits.check_speaker_ids`. A missing column or empty IDs give a problem: stop and ask. There is no fallback, because without speakers S1 can't be checked.
- **`r8_supported(form)`** reports, each as a problem ending in `(R8)`:
  - an unknown model type, feature type or scaler (checked with F4's value lists);
  - model parameters that switch off a safeguard: `tuning_params`, `k_fold_cross`, `loso` and `logo` use folds that ignore speakers (S2), and `random_seed` is set by the compiler only;
  - requests no compiler step supports yet: `extra_datasets`, `features.selection` (needs F10), `preprocessing.resample_hz` and `segment` (separate Nkululeko modules).

  Each is refused rather than silently dropped.
- **`r9_power(n_test_speakers)`** returns an "under-powered" note when the test set has fewer than 30 speakers. It's a note for the report, not a refusal: DementiaNet (25 test speakers) is flagged, DementiaBank (59) is not.

### `apply_rules(form)`

```python
result = RuleResult(form)
for rule in FORM_RULES:
    step = rule(result.form)
    result.form = step.form
    result.divergences += step.divergences
    ...
```

The form-only rules run in a fixed order (R1, R2, R3, R4, R5, R6, R8).
Each sees the form as corrected by the rules before it. R7 and R9 need the
data, so the compiler calls them itself after loading.

### `NEVER_WRITE` and `never_written(cfg)`

A list of `(section, key pattern, value)` settings that no compiled INI
may contain:
- `EXP.balancing` (does nothing in Nkululeko);
- `sample_selection` in `[EXPL]`, `[RESAMPLE]`, `[PLOT]` or `[SEGMENT]` (ignored by Nkululeko; F4's findings);
- `EXP.sample_selection = all`;
- `split_strategy = random`, `speaker_split` or `balanced` (Nkululeko's own splits, which no one checks for overlap);
- the speaker-blind fold keys.

`never_written(cfg)` returns every such line found in a parsed INI. The
compiler runs it on each INI it writes, as a last check that no rule was
bypassed.

## Python ideas used

- **Functions as values.** `FORM_RULES` is a tuple of functions, and `apply_rules` calls each in turn (`rule(result.form)`). Adding a rule means adding it to the tuple.
- **`field(default_factory=list)`** in a dataclass gives each `RuleResult` its own empty list. A plain `= []` default would be shared by every instance, a classic Python trap.
- **`fnmatch.fnmatchcase(key, "*.split_strategy")`** matches shell-style patterns: `*` stands for any text, so it matches `train.split_strategy` and `dev.split_strategy`.
- **`pytest.mark.parametrize`** with small `lambda` functions: each case changes one field of the form, so one test function covers eight refusals.

## Design choices

- **Correct on a copy, keep the request.** The original form is the record of what was asked; the divergence says what was done.
- **Refuse rather than guess** for R7 and R8. That includes `extra_datasets`, which I added during the build as the conservative choice.
- **A final check on the written INI** (`never_written`) in addition to the form rules, so a future bug in the compiler can't quietly write a leaky setting.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_rules.py -v
```

Expected: `42 passed`.

Apply the rules to a deliberately leaky form:

```bash
python -c "
from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.rules import apply_rules
f = load_form('examples/autostudy/dementianet_form.yaml')
f.evaluation.choose_on = 'test'
f.evaluation.seeds = 5
f.features.sample_selection = 'all'
for d in apply_rules(f).divergences:
    print(d.rule, '|', d.requested, '->', d.applied, '|', d.reason)
"
```

- `load_form` reads the example form.
- The next three lines make it leaky in three ways.
- `apply_rules` returns the corrected form and the divergences; the loop prints them.

Expected: three lines for R2, R4 and R6, for example
`R2 | choose_on = test -> choose_on = validation | choosing settings by test score ...`.

## What the tests check

- A clean form (the example) triggers no rule and keeps the same form.
- **Each correcting rule:**
  - it fires on its leaky value, with the right corrected field and exactly one divergence of its rule;
  - it does nothing otherwise;
  - the input form is unchanged (R1, and the all-rules test).
- R5 does nothing for each of the 12 balancing methods.
- R7: empty IDs (None and blank) are counted, a missing column is reported, and the table name is in the message.
- R8: eight parametrized refusals, each giving exactly one problem; `selection` is refused with "needs F10".
- R9: 59 and 30 speakers give no note; 25 gives the note.
- A form with five leaky requests gives divergences R1, R2, R3, R4, R6 in that order, with every field corrected.
- The rule order is fixed. `CompileError` lists its problems.
- `never_written`: a clean INI passes; eight forbidden settings are each found, including a quoted `'speaker_split'`.
- **Not tested yet:** the S1 divergence for a re-split official split, and calling R7/R9 on real data. Both happen in the compiler (F3b).

## Open questions

1. `extra_datasets` is refused for now (added during the build; see the design's "Changes during build"). Combining datasets would need a decision on how S1 treats speakers across datasets.
