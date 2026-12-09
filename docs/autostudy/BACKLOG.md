# autostudy backlog

Known problems found while building, with the feature or pull request that
should fix them. Each entry says what is wrong, where, why it matters and
who fixes it.

## SVD recipe (`data/svd/process_database.py`): for F9 / PR-D

Found 8 December 2026 while designing F1. Not fixed yet.

1. **The speaker ID is dropped.** In the `data/svd/*.lst` files, column 1
   (index 0) is the recording session ID and column 4 (index 3, "column D")
   is the speaker ID. The script keeps only `file` (built from column 1) and
   `label`, so the CSVs it writes have no speaker column.
   *Why it matters:* without speaker IDs, the speaker-disjoint checks (S1, S2)
   cannot run, and the compiler must stop and ask (refusal rule R7). As
   shipped, SVD cannot be used by autostudy.
   *Fix:* write a `speaker` column (from index 3) to every CSV, and add
   `data/svd/autostudy.yml` once the registry (F1b) exists.

2. **Two missing commas in `audio_types`.** Python joins two string literals
   written next to each other into one string. So `'i_l' 'i_h'` becomes
   `'i_li_h'`, and `'all' 'aiu'` becomes `'allaiu'`.
   *Why it matters:* the script never writes CSVs for `i_l`, `i_h`, `all` or
   `aiu`. Instead it writes CSVs for the names `i_li_h` and `allaiu`, which
   point to audio files that do not exist.
   *Fix:* add the two commas.

3. **Minor:** the `print(f"Number of {name} samples: ...")` line runs after
   the inner loop, so it reports the size of the last audio type only.

## CNN load-path test fails on GPU machines: small upstream fix

Found 8 December 2026 while running `pytest tests/` for F1a. Not fixed yet.

`tests/models/test_model_cnn_load_path.py::test_load_path_builds_a_usable_model`
fails on a machine with a GPU:

```
RuntimeError: Input type (torch.FloatTensor) and weight type
(torch.cuda.FloatTensor) should be the same
```

*Cause:* `CNNModel.load_path` moves the model to the GPU when one is
available, but the test builds its input with `torch.rand(2, 3, 256, 256)`,
which stays on the CPU. CI installs CPU-only torch, so the test passes there.
With the GPU hidden (`CUDA_VISIBLE_DEVICES=""`) it passes on the A100 server
too.

*Why it matters:* `pytest tests/` on the A100 server always shows this one
failure, which can hide a real one.

*Fix:* create the test input on the model's device, e.g.
`torch.rand(2, 3, 256, 256, device=next(model.model.parameters()).device)`.
A small, separate upstream pull request from upstream `main` (only with
abou's OK).

## DementiaNet official split shares speakers between train and val: S1 / F3, possible upstream fix

Found 8 December 2026 while designing F1b. Not fixed yet.

The shipped split `data/dementianet/dementianet_{train,val,test}.csv` has
111 / 23 / 25 speakers. **18 of the 23 validation speakers also appear in
train.** Train–test and val–test share no speakers, so the test set is clean.

*Cause:* `data/dementianet/process_database.py`, line 108 (lines 108–110):

```python
train_files_final, val_files, train_labels_final, val_labels = train_test_split(
    train_files, train_labels, test_size=0.1, random_state=42, stratify=train_labels
)
```

It splits the list of **files**, not speakers, so a speaker's recordings can
land on both sides. The resulting val set has only 23 files.

*Why it matters:* the search loop (F5) chooses settings on the validation
split. On this split those choices would be made on speakers the model has
already seen in training, which is the leak S1 exists to stop.

*Agreed handling (abou, 8 December 2026):*
- The registry (F1b) records the overlap in the `notes` of
  `data/dementianet/autostudy.yml`; it does not change the split.
- S1 (`splits.py`) fails on this split, as on any official split that is not
  speaker-disjoint.
- F3 keeps the official test set unchanged and locked, merges train and val,
  splits them again by speaker (stratified by label), and logs the
  divergence.

*Possible upstream fix:* split by speaker in `process_database.py` (for
example with scikit-learn's `StratifiedGroupKFold` or `GroupShuffleSplit`,
grouped by `speaker`) and regenerate the CSVs. A small, separate pull
request from upstream `main`, only with abou's OK.

## Shipped INI files use keys Nkululeko ignores: small upstream fix (with PR-A)

Found 8 December 2026 while building F4. Not fixed yet.

Checking all 265 shipped experiment INI files against the key inventory
(`nkululeko/config_keys.json`) found about 135 uses of keys that Nkululeko
never reads, so they are silently ignored. The full table is in
`docs/autostudy/explained/F4a-key-inventory.md`. The largest groups:

- `PLOT.best_model` (51 files): reading it was removed in commit `ed623a98`
  (August 2025), but `docs/source/ini_file.md` (line 804) still documents it.
- `RESAMPLE.`, `EXPL.`, `PLOT.` and `SEGMENT.sample_selection` (46 files):
  Nkululeko reads `EXP.sample_selection`. This includes both dementia recipes:
  `data/dementianet/exp.ini` sets `[EXPL] sample_selection = all` and
  `data/dementiabank/exp.ini` sets `[RESAMPLE] sample_selection`. For S6 our
  compiler must write `EXP.sample_selection`.

The validator also found 10 values that make Nkululeko stop at run time:

- `FEATS.type` written without a list (`type = os`) in 8 example files;
- `FEATS.type = ['wav2vec']` in `examples/exp_emodb_wav2vec_mlp.ini`;
- `split_strategy = train_test` in `examples/exp_scaling_demo.ini`.

*Fix:* correct or remove the keys, and update `ini_file.md`. A separate,
small upstream pull request, best opened together with PR-A as evidence;
only with abou's OK.

## The key inventory cannot see eval()-read keys: F4a follow-up

Found 8 December 2026 while building F4b.

About 43 places read a value with `eval(config_val(...))` or
`ast.literal_eval(config_val(...))`. For those keys only Python spellings work
(`True`, not `true`), but the inventory records them as kind `any`, because
the scanner only looks at `config_val_bool` and `config_val_list`. F4b adds
exact True/False rules by hand for the keys the compiler writes
(`EXP.save`, `DATA.<db>.absolute_path`).

*Possible fix:* teach `ConfigAccessVisitor` to recognise these wrappers and
record a kind `literal` (the value must be a Python literal).

## Nkululeko writes the sample index in two layouts: small upstream fix

Found 9 December 2026 while building F6 (runner).

The class-probability file `results/run_0/pred_<target>_<model>.csv`
(`Reporter.print_probabilities`) normally starts with three columns
`file,start,end`, like the `EXP.save_test` file. In a run whose data CSV had
no `gender` column, it instead had one unnamed first column holding the
text of the index tuple:

```
,a,b,predicted,truth,uncertainty,correct
"('/.../03b10Ec.wav', Timedelta('0 days 00:00:00'), Timedelta('0 days 00:00:03.202000'))",0.5,0.5,a,a,,True
```

The `save_test` file of the same run kept the three columns, with `start`
written as `0 days` rather than `0 days 00:00:00`.

*Why it matters:* anyone joining the two files (as our runner does, for
ROC-AUC) has to handle both layouts and both time spellings. `runner.py`
does (`_with_key`), and its tests cover both.

*Fix:* write the probabilities with the same MultiIndex handling as
`save_test` (e.g. `reset_index()` before `to_csv`). Not investigated further:
the exact condition (missing `gender` column, or another difference between
the two runs) is to be confirmed. A small upstream pull request, only with
abou's OK.


## `EXP.balancing` crashes Nkululeko: small upstream fix

Found 9 December 2026 (F3a/F6x).

- **Where:** `modelrunner.py:342` calls `self.util.balance_data(...)` when `EXP.balancing` is set, but `Util` has no such method. The only `balance_data` is `LegacyDataBalancer.balance_data` in `balance.py:242`, which is a no-op.
- **What happens:** any value of `[EXP] balancing` ends the run with an `AttributeError`. The working key is `[FEATS] balancing` (training data only, `modelrunner.py:603`).
- **autostudy's guard:**
  - the compiler never writes it (`NEVER_WRITE`, F3a);
  - the validator reports it in any INI (`KNOWN_TRAPS`, F6x).
- **Upstream:** yes, small. Route `EXP.balancing` to `DataBalancer`, or remove the key and point to `FEATS.balancing`. Only with abou's OK.

## `EXP.save_test` is written relative to the start folder: small upstream fix

Found 9 December 2026 (F3b).

- **Where:** `testing_predictor.py:58/75/84` write the file with `df.to_csv(self.name)`.
- **What happens:** a relative `save_test` lands in whatever folder Nkululeko was started from, not in the experiment folder.
- **autostudy's guard:**
  - the compiler writes an absolute path (F3b);
  - the validator reports a relative one (`KNOWN_TRAPS`, F6x).
- **Upstream:** yes, small. Resolve the path against `EXP.root`/`EXP.name`, or document the behaviour. Only with abou's OK.

## XGB and SVM ignore `MODEL.random_seed` (fixed at 42): upstream candidate

Found 8 December 2026 (F3).

- **Where:**
  - `model_xgb.py:41` (`xgb_params["random_state"] = 42`);
  - `model_xgb.py:108` (the early-stopping validation split);
  - `model_svm.py:27`.
- **What happens:** `MODEL.random_seed` has no effect on these models. Repeated runs differ only through the data split.
- **autostudy's guard:** none in code. For xgb and svm the 20 seeds vary the speaker split only; Nkululeko fixes the model seed at 42. The S1S4 and F11 explanations say so, and the report (F7) will too. The compiler writes `random_seed` only for the models that read it (`SEEDED_MODELS`, F3b).
- **Upstream:** yes. Use `MODEL.random_seed` when it is set, and keep 42 as the default. Only with abou's OK.

## A cached split is reused by `EXP.name` and file times: documentation note

Found 8 December 2026 (F3).

- **Where:** `utils/dataframe.py:289–330`, `should_reuse_split`.
- **What happens:** Nkululeko keeps the split under `<EXP.root>/<EXP.name>/store/` and reuses it when the cache files exist and the data source is not newer than the cache. Running a *different* split under the same name, with source files that are older than the cache, reuses the old split silently.
- **autostudy's guard:**
  - every compiled INI has a unique `EXP.name` (F3b);
  - every compiled INI has `[DATA] no_reuse = True` (F6x).
- **Upstream:** maybe. It works as designed, so a sentence in the docs would do.

## Imported features still read every audio file: possible upstream improvement

Found 9 December 2026 (F6).

- **Where:** `audformat.utils.to_segmented_index(..., allow_nat=False)` in `data/dataset.py:404/408` and `:527/530/533`, plus the CSV loader's segmented index. These read each file's duration.
- **What happens:** even with `FEATS.type = ['import']`, Nkululeko opens every audio file once. Results are unchanged; it only costs time on large datasets, and needs the audio to be present.
- **autostudy's guard:** none needed. The runner's integration test uses the shipped `data/test/audio` for this reason.
- **Upstream:** maybe. Skip the duration read when `start`/`end` are given or the features are imported. Only with abou's OK.

## MLP best epoch is chosen on the evaluation split: upstream candidate

Found 9 December 2026 (F5 design).

- **Where:** `runmanager.py`, `get_best_result` → `search_best_result` (lines 292–320). It ranks the epochs of a run by `r.result.test`.
- **What happens:** MLP best epoch is chosen on the evaluation split (runmanager.py get_best_result), which is the test set in a normal run; overestimation risk.
- **autostudy's guard:** MLP is not in the search space (`space.NOT_AVAILABLE`, F5a), and the form can't set `EXP.epochs`.
- **Upstream:** candidate. Pick the epoch on a validation split (e.g. with `traindevtest`), or report the last epoch. Only with abou's OK.
