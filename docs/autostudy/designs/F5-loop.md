# Design F5: the self-adjusting loop (`space.py`, `proposer.py`, `cache.py`, `loop.py`)

Status: design for review (9 December 2026). No code yet.
Branch: `design/F5-loop`, from the tip of `feat/F6x-nkulu-guards`.

## What and why

The loop improves a study's configuration on its own, within a time
budget, without ever looking at the test set (plan §3 F5). It starts from
the configuration compiled from the prompt and tries **one change at a
time**. A change is kept only if the mean validation UAR over 3 search
seeds rises by more than δ. When a budget runs out, it picks a final
configuration with the one-standard-error rule and hands it to a single
final evaluation, which opens the test lock exactly once.

**Nobody writes INI text.** A change is "set this one form field to this
value from the search space". The compiler (F3) then checks and compiles
the new form exactly as it does the first one: rules R1–R9, F4's
validator, the known traps (F6x) and the test lock (S3). The proposers,
the LLM included, only ever see forms, the search space and validation
scores.

## Already in Nkululeko?

Partly; none of it is usable as is:
- `nkululeko.optim` (grid, random and halving search) and `flags` (Cartesian sweeps) pick their best configuration by the reported result. That is the test score unless `traindevtest` is set (`flags.py`, "BEST CONFIGURATION").
- Neither has a time budget, a validation-only rule, a per-change log or a locked test set (plan §3 F5).

We reuse Nkululeko as a subprocess through the runner (F6). We reuse
nothing from `optim` or `flags`.

## The split: five parts, not three

The plan sizes F5 as M–L. The code adds one part to your proposed split.
The feature cache needs a compiler change (`FEATS.type = ['import']`) and
a real-Nkululeko equivalence test, so it gets its own branch.

| Part | Branch | Contents | Code (est.) | Depends on |
|---|---|---|---|---|
| **F5a** | `feat/F5a-space` | `space.py` (dimensions, `Change`, `apply_change`), `proposer.py` (`Proposer` protocol, `RandomProposer`, `CoordinateProposer`), the `Attempt` fields | ~260 | F6x |
| **F5w** | `feat/F5w-feature-cache` | `cache.py` (warm-up), compiler import mode | ~150 | F5a |
| **F5b** | `feat/F5b-loop` | `loop.py`: baseline, steps, keep/revert, budgets, stopping, one-SE selection, `best_form.yaml` | ~250 | F5w |
| **F5d** | `feat/F5d-final` | `final_evaluation`: lock release, final + null runs, test-feature warm-up | ~120 | F5b |
| **F5c** | `feat/F5c-llm-proposer` | `LLMProposer`, prompt, recordings | ~150 | F5a, F2b merged |

If F5b stays under 300 lines with the final evaluation included, F5d is
folded into it; I'll say so at build time.

## 1. What a change is

### The form fields the loop can change (checked in `form.py`)

| Search dimension | Form field | INI key written by F3 | Status |
|---|---|---|---|
| feature type | `features.feature_types` (list) | `FEATS.type` | ✔ |
| scaling | `features.scale` (str or null) | `FEATS.scale` | ✔ |
| balancing | `balancing` (top-level) | `FEATS.balancing` (training data only, R5) | ✔ |
| model | `model.model_type` | `MODEL.type` | ✔ |
| model parameter | `model.model_params[<key>]` | `MODEL.<key>` | ✔ (keys checked by F4) |

### Plan dimensions the form or compiler can't express yet: left out

| Plan dimension | Why not now | What would enable it |
|---|---|---|
| feature selection `k` ∈ {all, 30, 15, 10, 5} | `features.selection` is refused by R8 until F10 exists | F10 (in-fold top-k), then add the dimension |
| openSMILE **ComParE** | The form has no field for `FEATS.set`, so `os` always means eGeMAPSv02 (Nkululeko's default, `feats_opensmile.py:55`) | A form field `features.opensmile_set`, an F1/F3 change |
| **MLP** | 1. The form can't write `EXP.epochs` (MLP trains for 1 epoch by default). 2. With more than one epoch, Nkululeko picks the best epoch by `result.test`, the evaluation split (`runmanager.py:157–187`, `get_best_result`). In a final INI that is the test set, so the epoch would be chosen on test data. | A form field for epochs, **and** a safe epoch rule (e.g. Nkululeko's `traindevtest` mode or a fixed epoch count without best-epoch selection). Verify before adding. |
| SVM `gamma` | Hard-coded to `"scale"` (`model_svm.py:25`; PR-C) | PR-C upstream |

None of these gets a workaround; they are listed in `search_space.yaml`
under `not_available`, so the report can say what wasn't searched.

### `Change` and `apply_change`

| Name | Inputs → output | What it does |
|---|---|---|
| `Change` (frozen dataclass) | `dimension: str`, `value: str \| int \| float \| bool \| None` | One field, one new value. |
| `Proposal` (frozen dataclass) | `change: Change`, `rationale: str` | What a proposer returns: the change plus one sentence. |
| `ChangeRefused(Exception)` | `reason: str` | Why a change can't be applied. |
| `apply_change(form, change, space) -> (StudyForm, list[str])` | form, change → new form and its side effects | Checks, in order: the dimension exists in the space; the value is allowed; the dimension applies to this form (e.g. `svm.C_val` only when the model is svm); the value differs from the current one. Then returns a deep copy of the form with that one field set. The list of side effects says, in words, what else changed (below). Raises `ChangeRefused` otherwise. |

**Coupled resets, declared rather than silent.** Two changes make other
fields meaningless:
- **A new `model.model_type`:** the old `model_params` belong to the old model. `apply_change` resets them to `{}` (Nkululeko's defaults), and the side effect says `"model_params reset to {} (were {...})"`.
- **A new `features.feature_types` while `features.feature_subset` is set:** the subset names belong to the old feature type. Nkululeko would only warn and silently use all features (`featureset.py:231–255`). `apply_change` resets the subset to null, again as a declared side effect. **Decision 7.**

Each side effect is written to the attempt record. The proposers see them
in the history.

## 2. The search space (`space.py`)

| Name | Inputs → output | What it does |
|---|---|---|
| `Dimension` (frozen dataclass) | `name`, `path: tuple[str, ...]` (form field path), `values: tuple`, `applies_to_model: str \| None` | One dimension. `path` e.g. `("model", "model_params", "C_val")`. |
| `UNIVERSE` | tuple of `Dimension` | Every dimension the code knows, with every value it could ever allow. Fixed in code and reviewed. |
| `NOT_AVAILABLE` | dict name → reason | The table above, for `search_space.yaml`. |
| `SearchSpace` (frozen dataclass) | `dimensions: tuple[Dimension, ...]` | The study's own space: a subset of `UNIVERSE`. |
| `load_space(form) -> SearchSpace` | form → space | Reads `form.search.search_space` (`dimension name → values`, an existing form field) and checks each name and value against `UNIVERSE`. An unknown name or value → `SpaceError` listing all of them. An empty space while `search_enabled` → `SpaceError` (no silent default). |
| `neighbours(form, space) -> list[Change]` | → changes | Every applicable single change from the form, in the fixed dimension order. Used by both non-LLM proposers and by the neighbour test. |
| `save_space(space, path)` | → `search_space.yaml` | The effective space plus `NOT_AVAILABLE`, for the report and pre-registration. |
| `form_key(form) -> str` | → hash | The SHA-256 of the form without `study` and `search`, so two forms with the same experiment settings share a key. Used to avoid running a configuration twice. |

### Proposed shared space v1 (also `examples/autostudy/search_space_v1.yaml`)

| Dimension | Values | Applies when |
|---|---|---|
| `features.feature_types` | `[praat]`, `[os]` (eGeMAPSv02); `[wavlm-base-plus]` *if the pilot shows it fits* (Decision 6) | always |
| `features.scale` | `null`, `standard`, `robust`, `speaker` | always |
| `balancing` | `none`, `ros`, `smote` | always |
| `model.model_type` | `svm`, `xgb`, `knn` | always |
| `svm.C_val` | 0.1, 1, 10 | model is svm |
| `svm.kernel` | `rbf`, `linear` | model is svm |
| `xgb.n_estimators` | 100, 300 | model is xgb |
| `xgb.max_depth` | 3, 6 | model is xgb |
| `xgb.learning_rate` | 0.1, 0.3 | model is xgb |
| `knn.K_val` | 3, 5, 11 | model is knn |
| `knn.KNN_weights` | `uniform`, `distance` | model is knn |

- All 7 model keys pass F4's key check today. I checked this with `validate_ini`; the schema stores keys in lower case, as `ConfigParser` does.
- F4 does not check model *parameter values*. So **every value** is covered by the neighbour test below, and one value per key by the slow real-Nkululeko test.
- `speaker` scaling fits a scaler on each speaker's own features, test speakers included (`scaler.py:127–131`). No labels are used, but it is transductive. It stays, because the DementiaNet baseline uses it; it is noted in the report.

## 3. Proposers (`proposer.py`)

| Name | Inputs → output | What it does |
|---|---|---|
| `Proposer` (Protocol) | `name: str`; `propose(form, space, history: list[Attempt]) -> Proposal` | The one interface. `history` is read from `attempts.jsonl` (search attempts only). |
| `RandomProposer(seed)` | → proposer | Draws uniformly from `neighbours(form, space)`, minus changes that would give a `form_key` already in `history`. It uses `random.Random(seed)`, so it is reproducible. Its rationale is `"random draw"`. If no untried neighbour is left, it raises `SpaceExhausted` (the loop stops, reason `space_exhausted`). |
| `CoordinateProposer()` | → proposer | Goes through the dimensions in `UNIVERSE` order and, for each, through its values in order. It proposes the first change not yet tried from the *current* form. Its rationale is `"coordinate: next value of <dimension>"`. Deterministic. |
| `LLMProposer(backend, ...)` | F5c | Same interface; it returns a `Proposal` via structured output. Designed in F5c. |

**History holds validation data only, structurally:**
- **`Attempt` has no field that could hold a test score.** F8's test of the field names stays, and is extended to the new fields.
- **The loop only ever runs search INIs.** Those are compiled in `search` mode, checked by the compiler's text test lock (F3b) and refused by `Manifest.before_run` (F8) if they named the test file. So no metric in the history can come from the test set.
- **The proposer gets `read_attempts(attempts.jsonl)`,** never `final.jsonl`.

### New `Attempt` fields (in `manifest.py`, F5a)

| Field | Meaning |
|---|---|
| `dimension`, `value` | The structured change. `change` stays as readable text, e.g. `"balancing: none -> smote"`. |
| `side_effects: list[str]` | Declared coupled resets. |
| `seed_metrics: list[dict]` | Validation metrics per search seed (empty when not run). |
| `kept: bool` | Whether this change became the current configuration. |
| `parent_key`, `form_key` | Which configuration it started from, and which it produced. |

`status` takes one of these values:
- `ok`;
- `refused` (with the reason in `error`, a new field);
- `inconclusive_budget`;
- `crash`, `config_error`;
- `duplicate` (the form was already tried).

## 4. The loop algorithm (`loop.py`, F5b)

| Name | Inputs → output | What it does |
|---|---|---|
| `Budget` (frozen dataclass) | `run_budget_s`, `max_runs`, `total_s`, `patience`, `delta` | From the form (§5). |
| `run_attempt(form, study_dir, registry, manifest, budget) -> AttemptRun` | → statuses and metrics per seed | Compiles in search mode for the 3 search seeds, calls `manifest.before_run` per INI, and runs the 3 INIs **in parallel** with `run_ini(timeout_s=run_budget_s)` (one thread each, F6x). |
| `attempt_status(results) -> str` | 3 `RunResult` → status | `ok` only if all 3 are ok. Any timeout → `inconclusive_budget`. Otherwise the worst of crash/config_error. |
| `mean_uar(seed_metrics) -> float` | → mean | The mean validation UAR over the 3 seeds. |
| `run_loop(form, proposer, registry, study_dir, budget, clock=time.monotonic) -> LoopResult` | → result | Steps 1–6 below. `clock` is injectable, so the tests can simulate time. |
| `select_final(attempts) -> Attempt` | ok attempts → the chosen one | The one-SE rule (§4.6). |
| `LoopResult` (dataclass) | `best_form`, `chosen_attempt_id`, `stop_reason`, `n_attempts`, `wall_s` | The output. `best_form.yaml` and `search_space.yaml` are written. |

### Steps

1. **Baseline.** Compile and run the form from the prompt (attempt 0, `change = "baseline"`). If the baseline is not `ok`, the loop stops with `stop_reason = "baseline_failed"`; there is nothing to improve on.
2. **One change per step.** `proposal = proposer.propose(current_form, space, history)`, then `apply_change`. In order:
   - a `ChangeRefused`, or a `CompileError` from `compile_study`, → status `refused`, logged, **costs one attempt**;
   - a `form_key` that is already in the history → status `duplicate`, costs one attempt and is not run.
3. **Run** the 3 seeds with the per-run budget. A timeout → `inconclusive_budget`. That configuration (its `form_key`) is never run again, because any later proposal producing it is a `duplicate`.
4. **Keep or revert.** Keep if `status == ok` and `mean_uar(new) > mean_uar(current) + delta` (strictly greater). Kept: `current = new`. Otherwise `current` stays (revert).
5. **Stop** when any one of these holds; the first one that holds is the recorded `stop_reason`:
   - `max_runs`: the number of attempts, baseline included, reaches `max_runs`;
   - `total_time`: elapsed loop time ≥ `total_s`. It is checked before each new attempt, and no attempt is started if fewer than `run_budget_s` seconds remain;
   - `patience`: `patience` attempts in a row without a keep (refused, duplicate and timeout count);
   - `space_exhausted`: the proposer has no untried change left.
6. **Select** with `select_final` over all `ok` attempts, baseline included (not just the kept path). Write `best_form.yaml`.
7. **Hand-off** (F5d): `final_evaluation(best_form, ...)` releases the test lock once.

### 4.6 The one-standard-error rule, made concrete

- `best` = the ok attempt with the highest mean validation UAR.
- `se_best` = SD of its 3 seed UARs / √3.
- **Candidates:** every ok attempt with mean ≥ `best.mean − se_best`.
- Among the candidates, pick the **simplest**, by the first of these that differs (**Decision 4**):
  1. **Fewest fields different from the baseline form**: closest to what the person asked for;
  2. **model rank**: knn < svm(linear) < svm(rbf) < xgb;
  3. **feature rank**: praat < os < SSL embedding (fewer and more interpretable features first);
  4. **balancing rank**: none < ros < smote;
  5. **the lower attempt `id`** (found earlier). This resolves any remaining tie, so the choice is always unique.

  `simplicity_key(attempt, baseline) -> tuple` returns exactly this tuple, and `select_final` takes the candidate with the smallest tuple.

## 5. Budgets: where they come from

| Budget | Proposed | Form field today? | Plan |
|---|---|---|---|
| `run_budget_s` | 300 | **yes**, `search.run_budget_s`, default 300 (one of the form's three documented defaults; `save_form` writes it out) | keep |
| `max_runs` | 40 | **yes**, `search.max_runs`, required when `search_enabled` | keep |
| `patience` | 8 | **yes**, `search.patience`, required when `search_enabled` | keep |
| total time | 3 h = 10 800 s | **no** | new field `search.total_budget_s`, required when `search_enabled`, **no default** |
| δ | 0.01 | **no** | new field `search.min_improvement`, required when `search_enabled`, **no default** |
| search seeds | 3 | no; the plan fixes 3 (§6.1), and `splits.search_seeds(3)` exists | constant `N_SEARCH_SEEDS = 3` in `loop.py`, not a field, because the plan fixes it |

The two new fields are added to `SearchSpec` in F5b (an F1 change). The
`limits_when_enabled` validator is extended, and the example forms, the
tests and the planner's recordings are updated (the F2b recordings must be
re-made; `make_hand_written.py` does that).

## 6. Feature caching (`cache.py`, F5w)

### What the code does today (checked)

- **Where features are stored.** Extracted features go to `<EXP.root><EXP.name>/store/<data_name>_<type>.<pkl|csv>` (`feature_extractor.py:55`, `feats_praat.py:29`, `feats_opensmile.py:112`).
- **When they are reused.** `Featureset._needs_extraction` → `should_reuse_file` (`utils/dataframe.py`): the file is reused **if it merely exists**, unless `FEATS.no_reuse` or `FEATS.needs_feature_extraction` is set. Nothing checks which rows the file holds.
- **So sharing one store is unsafe:** `train_praat.pkl` from seed 0 holds seed 0's training speakers, and seed 1 would silently reuse it.
- **And today every run extracts again:** our INIs have a unique `EXP.name` per run (F3b) and `DATA.no_reuse` (F6x).

### Direction (yours, checked): warm-up, then `import`

- **`feats_import.py`** reads the import table, makes a segmented index, and keeps the rows whose index is in the run's own `data_df` (`df[df.index.isin(self.data_df.index)]`). It does this for every split, because the train and test sets each get their own `FeatureExtractor`. It writes no store file, so there is nothing to reuse wrongly.
- **Row order is safe.** `FeatureExtractor.extract` then calls `Featureset.filter()` → `util.filter_filepath(data_df, df)`, which returns the features **in `data_df`'s row order** (`util.py:435–460`). The models pair features and labels by position, so this matters, and it holds.
- **Scaling** is still fitted per run, on that run's training features (`scaler.py:91`), because the import table holds raw features.
- **A sample missing from the table** gives fewer feature rows than labels. The warm-up must therefore cover every file; the equality test also compares the row counts.
- **Problem 5 (F6x BACKLOG):** `import` still opens every audio file for its duration. That cost stays in every run and is counted inside the 300 s; it isn't fixed here.

### Functions (F5w)

| Name | Inputs → output | What it does |
|---|---|---|
| `warmup_ini(feature_type, files_csv, audio, out_dir) -> str` | → INI text | One Nkululeko run that extracts `feature_type` for every file in `files_csv`, with `FEATS.store_format = csv`. **The exact mechanism** (which databases and split strategy make Nkululeko extract all rows of one table without needing a separate test set) **is verified first in the build.** If no clean INI works, I stop and report before going on. |
| `warm_up(form_types, pool_csv, audio, cache_dir, timeout_s) -> dict[str, Path]` | feature types → one table per type | Runs the warm-up per type through `run_ini`. Copies the store file to `cache_dir/<type>.csv`, with a SHA-256. Records `wall_s` per type in `cache_dir/warmup.json`, reported separately. |
| `compile_study(..., feature_tables: dict[str, Path] \| None = None)` | F3 change | When tables are given, `FEATS.type = ['import']`, `FEATS.import_file = [<table of the form's type>]`, `FEATS.import_files_append = False` (column-wise, correct for one or more types). `FEATS.features` (subset) and `scale` stay as they are. The table's hash goes into `CompiledStudy.split_hashes` as `features_<type>`, so it ends up in the manifest. |

**The test set stays locked during warm-up.** For the search, the
warm-up covers only the **pool** files (train + dev for all seeds; the
test speakers were taken out once, F3b). The test files are extracted
only in `final_evaluation`, **after** the lock is released (F5d).
Extraction is per file and uses no labels, so it can't leak. But keeping
test audio untouched until the release is simpler to defend. **Decision 6.**

## 7. What the 300 s count: a decision for you

**Proposal:**
- **Per attempt, not per seed.** The 3 seeds of an attempt run in parallel, each with `run_ini(timeout_s=300)`, so one attempt takes at most about 300 s of wall time. That matches "5 minutes per run" on the whiteboard, read as "per configuration tried". Any seed timing out makes the whole attempt `inconclusive_budget`, since a mean over fewer than 3 seeds isn't comparable.
- **Counted:** Nkululeko's start, reading the CSVs, loading the imported features (including problem 5's duration read), scaling, balancing, training and predicting on dev, and writing predictions.
- **Not counted:** warm-up extraction (timed and reported separately) and the loop's own compile time (it is counted in the 3-hour total).
- **Why:** extraction depends on the feature type and the hardware, not on the configuration. Counting it would make the budget favour cheap features rather than good configurations.
- **Alternative:** 300 s per seed, run one after another, so up to 900 s per attempt. It is simpler to explain per run, but it triples the time per attempt and fits only about 12 attempts in 3 hours.

## 8. Logging

- **`attempts.jsonl`:** one `Attempt` per attempt (§3), baseline included, written with `append_jsonl` (flushed and fsynced, F8) as soon as the attempt ends. That includes refused and duplicate attempts.
- **Every run's INI hash** goes into `manifest.json` (`add_inis`). The `threads` of the attempt's runs go into `Attempt.threads` (F6x).
- **At the end:** `best_form.yaml` (the chosen form, written with `save_form`), `search_space.yaml`, and a `loop.json` with the `LoopResult` (stop reason, chosen attempt and wall time).
- **`final.jsonl`** is written only by `final_evaluation` (F5d).

## 9. Tests

All tests use the **fake Nkululeko** (F6), extended with
`behave = scripted`: it reads the UAR to report for each `(form_key,
seed)` from a JSON file next to the INI, and writes matching predictions.
They also use seeded proposers and an injectable clock. No real runs, no
network.

**F5a (`test_space.py`, `test_proposer.py`):**
- `load_space` accepts the v1 space, refuses an unknown dimension or value (listing all of them), and refuses an empty space while enabled.
- `apply_change`:
  - refuses wrong values, inapplicable dimensions and no-op changes;
  - returns a copy, leaving the original form unchanged;
  - a model change resets the params, with a side effect;
  - a feature type change with a subset resets the subset, with a side effect.
- **Every single-change neighbour of the DementiaNet baseline** compiles in search mode, and every INI passes `validate_ini` (F4 + known traps) and the test lock.
- `RandomProposer` gives the same sequence for the same seed and a different one for another seed. It never proposes a tried `form_key`, and raises `SpaceExhausted` when everything was tried.
- `CoordinateProposer` follows the fixed order.
- `Attempt` has no field containing "test", including the new fields.

**F5w (`test_cache.py`):**
- the compiler import mode writes the expected `FEATS` lines (a golden INI), and records the table hash;
- **slow, real Nkululeko:** on `data/test` (8 files), a run with `os` features extracted normally and a run importing the warm-up table give the same predictions and metrics, and the same row count.

**F5b (`test_loop.py`):**
- **keep/revert:** scripted UARs: a gain of more than δ is kept; a gain of exactly δ is reverted; a drop is reverted.
- **each stopping rule** on its own: `max_runs`, `total_time` (fake clock; no attempt starts when less than `run_budget_s` remains), `patience` (counting refused and timeout attempts), `space_exhausted`, and `baseline_failed`.
- **a refused change costs one attempt** and is logged with its reason.
- **a timeout is not retried:** a proposer scripted to propose the same change again gets `duplicate`, and no second run happens (counted through the fake's log).
- **one-SE selection** on hand-made attempts: a simpler candidate within one SE wins; one just outside doesn't; each tie-break level decides once; the `id` decides last.
- **no test path in any search INI:** all INIs written by the loop pass `check_test_lock`; `manifest.test_access == 0` after the loop.
- **the proposer's history never holds test data:** a spy proposer records every history it gets. Every attempt's `ini_paths` are search INIs, and no record has a test-like key or a value from `final.jsonl`.
- `best_form.yaml` loads back and equals the chosen attempt's form.

**F5d (`test_final.py`):**
- `final_evaluation` releases the lock **exactly once** (a second call raises `TestLockError`);
- `test_access` equals 20 final + the null runs;
- `check_test_access()` is empty;
- **the test-feature warm-up runs only after the release** (call order recorded).

**Slow (one test, F5b):** the loop with `CoordinateProposer` on `data/test`, with real Nkululeko, imported features, `max_runs = 3`. Status ok, 3 attempts logged, `best_form.yaml` written.

## 10. Decisions for abou

1. **The split of F5.**
   - *Recommendation:* five parts: F5a space + proposers, F5w feature cache, F5b loop, F5d final evaluation (folded into F5b if it fits under 300 lines), and F5c LLM proposer after F2b.
   - *Alternative:* your three parts, with the cache inside F5b. F5b would then be about 400 lines.
2. **What the 300 s count.**
   - *Recommendation:* training + validation of one configuration, including Nkululeko's start-up and the import's audio-duration read, excluding warm-up extraction (§7).
3. **Per-seed or per-attempt budget.**
   - *Recommendation:* per attempt; the 3 seeds run in parallel, each under a 300 s timeout, and any timeout makes the attempt inconclusive.
4. **The complexity order for the one-SE rule.**
   - *Recommendation:* fewest fields changed from the baseline, then model rank (knn < svm-linear < svm-rbf < xgb), then feature rank (praat < os < SSL), then balancing rank (none < ros < smote), then the earlier attempt.
   - *Alternative:* skip "distance from baseline" and use only the fixed ranks.
5. **The exact search space.**
   - *Recommendation:* v1 as in §2: 3 to 4 feature types, 4 scalings, 3 balancings, 3 models with 2 to 3 parameters each.
   - Leave out, listed under `not_available`: k selection (until F10), ComParE (until a form field), MLP (until epochs and a safe epoch rule), SVM gamma (until PR-C).
   - Do you want the ComParE form field, or the MLP epoch question, scheduled now?
6. **How feature caching works.**
   - *Recommendation:* warm-up per feature type into one table outside any experiment folder, then `FEATS.type = ['import']`.
   - The pool files are extracted before the search; the test files only after the lock is released.
   - One SSL embedding (WavLM base+) is included only if the pilot shows that its warm-up fits. It needs a one-time model download and the GPU; neither is used in tests.
7. **Coupled resets** (a model change resets params; a feature type change resets the feature subset).
   - *Recommendation:* allowed, as declared side effects in the attempt record.
   - *Alternative:* refuse such changes, which would freeze the feature type for forms with a subset (e.g. the DementiaBank author configuration).
8. **New form fields** `search.total_budget_s` and `search.min_improvement`, required when the search is enabled, with no defaults.
   - *Recommendation:* yes, in F5b; this means re-making the F2b recordings.
9. **A change that triggers a compiler correction** (a new divergence compared with the baseline).
   - *Recommendation:* treat it as `refused`, so the search never wanders into configurations that the rules had to fix. With space v1 this can't happen; the check is a guard.

## abou's review (9 December 2026)

Go for **F5a only**, with all nine recommendations as written. F5w, F5b,
F5d and F5c come later, one at a time, after review. F5a also adds one
BACKLOG entry: the MLP best epoch is chosen on the evaluation split
(`runmanager.py`, `get_best_result`).

## Changes during build: F5a (9 December 2026)

- **Space values are scalars.** The form's `search_space` holds only strings, numbers and booleans, so the space can't write `[praat]` or `null`. `space.field_value` translates two dimensions:
  - `features.feature_types: "praat"` → `["praat"]`;
  - `features.scale: "none"` → `null`.

  The alternative, widening the form's type, is an F1 change and is left to you (open question 1 in the explanation).
- **`Change.value` is never `None`**, because of the translation above.
- **`UNSET`** marks a model parameter the form doesn't set. It differs from every value, so `xgb.max_depth: 6` is proposed even though 6 is Nkululeko's default (open question 2).
- **`untried_neighbours`** is shared by both proposers. "Tried" means any attempt with the same `form_key`, whatever its status.
- **`ATTEMPT_STATUSES`** lists the six statuses in `manifest.py`. The eight new `Attempt` fields are required, like the old ones.
- **`examples/autostudy/search_space_v1.yaml`** leaves out `wavlm-base-plus`, which `UNIVERSE` allows (Decision 6: only after the pilot).
- **The neighbour test** also compiles the neighbours of the baseline switched to svm and to knn (24 forms), so every value of v1 is compiled. It checks that the divergences equal the baseline's (Decision 9).

## abou's review of F5a, and go for F5w (9 December 2026)

F5a approved as is. Keep the scalar spelling ("praat", "none"), keep
default-equal parameters, size fine. Add a comment on `form_hash` vs
`form_key` (done in F5w). Build F5w as designed, after verifying a clean
warm-up INI first.

## Changes during build: F5w (9 December 2026)

- **Features are extracted per database, not per split** (`Datasplitter.extract_feats_for_datasets`), with the store file `<database>_<type>_all.<fmt>`. §6 said "per split"; the import still filters each database to its own rows, and `filter_filepath` still aligns each split with its labels. Checked by the slow test.
- **The verified warm-up INI.** Nkululeko's own `speaker_split` on one database failed on `data/test`: one test sample, so one class. The INI that works has:
  - two databases: `pool` (every pool file, `split_strategy = train`) and `probe` (its first two files, `split_strategy = test`);
  - a dummy label `warmup_label` (a/b alternating);
  - `knn`;
  - `DATA.no_reuse` and `FEATS.no_reuse`, and `FEATS.store_format = csv`.
- **`warm_up` takes split CSVs** rather than one `pool_csv`, and builds the pool itself (`pool_table`). It also takes `env` and `command`, passed to `run_ini`.
- **The compiler checks the tables:** a table for every type, a row for every file used, and (search mode) no test-set file. These are three `CompileError`s, not warnings, because Nkululeko itself would drop a sample with no features with only a warning.
- **Equivalence result:** identical predictions and metrics, and feature matrices equal in rows, order, columns and float32 values. Imported features are float64 copies of Nkululeko's float32 values.
