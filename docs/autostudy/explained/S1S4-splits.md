# S1/S4: speaker-disjoint splits and seeds

## What it does, in plain words

A model can look good simply because it has heard the same person before:
if a speaker's recordings are in both train and test, it may recognise the
voice rather than the condition. **S1** forbids that. No speaker may appear
in two of train, dev and test, and `splits.py` checks this with an
assertion after every split it builds, official splits included.

**S4** says how a seed changes the split. The test set is fixed once per
study; each seed re-splits only the remaining speakers into train and dev,
stratified by label. The compiler (F3) calls these functions and writes
the resulting tables to `splits/`.

For xgb and svm the 20 seeds vary the speaker split only; Nkululeko fixes the model seed at 42. (`model_xgb.py:41`, `model_svm.py:27`; see `BACKLOG.md`.) For the
models that read `MODEL.random_seed` (MLP, LSTM and others), the seed also
changes the model's starting point.

## Files

- `nkululeko/autostudy/splits.py`: the checks, the split builders, the seed lists, and reading and writing the CSVs.
- `tests/autostudy/test_splits.py`: 20 tests, including one property-based test.
- `requirements-test.txt`, `requirements-test.lock`: the new test dependency `hypothesis` (its own commit).
- `docs/autostudy/designs/S1S4-splits.md`: the approved design, with "Changes during build" at the end.

## How it works, function by function

### The S1 checks

**`check_speaker_ids(df, speaker_col)`** returns a list of problems: no
such column, or rows with an empty ID. An empty list means every row has a
speaker. The compiler uses it for rule R7 (stop and ask; never guess
speakers).

**`shared_speakers(parts, speaker_col)`** takes a dict such as
`{"train": df1, "dev": df2, "test": df3}` and returns, for every pair of
parts, the speakers both contain:

```python
for first, second in combinations(parts, 2):
    common = set(parts[first][speaker_col]) & set(parts[second][speaker_col])
```

- `combinations(parts, 2)` gives every pair of keys once: (train, dev), (train, test), (dev, test).
- `set(...) & set(...)` is the set intersection: the IDs in both.

**`assert_speaker_disjoint(parts, speaker_col)`** is S1 itself. It raises
`SpeakerOverlapError` if any pair shares a speaker. The message names the
pair, the count and up to 10 IDs, e.g. `train and dev share 18 speakers:
DEMENTIANET_...`. Every split builder below calls it before returning, and
`write_split` calls it again before writing.

### Building blocks

**`speaker_labels(df, speaker_col, label_col)`** gives each speaker one
label, which is what the split is stratified by. If a speaker has several
labels, it takes the most frequent one; a tie goes to the alphabetically
first, so the answer never depends on row order. In DementiaNet and
DementiaBank every speaker has exactly one label (checked).
**`mixed_label_speakers`** lists the speakers with more than one label, for
the divergence notes.

**`held_count(n_speakers, share)`** turns a share into a number of
speakers: `round(share * n)`, at least 1, and leaving at least 1 behind.
For example, `held_count(116, 0.2) == 23`.

**`split_by_speaker(df, speaker_col, label_col, n_held, seed)`** is the
core. It holds out `n_held` speakers, stratified by label, and returns
`(rest, held)`:

```python
labels = speaker_labels(df, speaker_col, label_col)
_check_stratifiable(labels, n_held)
_, held_speakers = train_test_split(
    list(labels.index), test_size=n_held,
    stratify=list(labels.values), random_state=seed,
)
is_held = df[speaker_col].isin(held_speakers)
return df[~is_held], df[is_held]
```

- It splits the **list of speakers**, not the rows. That is the whole difference from the DementiaNet recipe, which split files and so put 18 speakers on both sides.
- `test_size=n_held`: an integer means a number of items, not a share.
- `stratify=...` keeps the label proportions similar on both sides.
- `random_state=seed` makes the draw repeatable: the same seed gives the same speakers.
- `df[speaker_col].isin(held_speakers)` marks the rows of the held-out speakers; `~` negates the mask, giving the rows of all the others.

`_check_stratifiable` stops early with a clear `SplitError` when a label
has fewer than 2 speakers, or when one side would be too small to contain
every label. Without it, scikit-learn fails with a less helpful message.
There is no fallback to an unstratified split (Decision 6).

### The splits

| Function | Used for | Test set |
|---|---|---|
| `official_split(parts, speaker_col)` | A clean official split, as seed 0 (DementiaBank) | Official |
| `resplit_train_dev(train, dev, test, ..., seed)` | An official split that fails S1 (DementiaNet, every seed), and seeds 1+ on a clean one | Official, unchanged |
| `lock_test(df, ..., test_share, test_seed)` | No official split: carve test **once** per study | Carved once |
| `seed_split(pool, test, ..., n_dev, seed)` | One seed's train/dev split of the pool | Passed in, unchanged |

`resplit_train_dev` pools train and dev, and gives the new dev as many
speakers as the official dev had (`dev[speaker_col].nunique()`; 23 for
DementiaNet). The size therefore comes from the data, not from a number
we chose.

Why `lock_test` exists: if each seed drew a new test set, final seed 7
could test on speakers the search (seeds 0–2) trained on and chose
settings with. Carving the test set once rules that out.

**Seed lists:** `search_seeds()` gives `[0, 1, 2]`, `final_seeds(20)` gives
`0..19`, and `permutation_seeds()` gives `0..9`.

### Files

- **`load_official_parts(info, filters)`** reads the CSVs named in the dataset's `autostudy.yml` and applies the form's filters with **`apply_filters`** (keep rows whose column value is listed). An unknown filter column is an error, not ignored.
- **`write_split(split, out_dir, speaker_col)`** checks S1 again, then writes `splits/seed<k>_train.csv`, `splits/seed<k>_dev.csv` and `splits/test.csv`, and returns each path with its SHA-256 hash (`sha256_file`). The test file is the same for every seed. If it already exists with different content, that is an error, never an overwrite.

CSVs are read with `dtype=str, keep_default_na=False`, so every value
stays exactly as written. Otherwise pandas would turn an empty cell into
`NaN`, or the ID `007` into the number 7.

## Python ideas used

- **`@dataclass(frozen=True)`** (`SplitSet`) generates `__init__` and the comparison methods from the field list. `frozen` forbids changing a field after creation, so a split can't be altered by accident on its way to the compiler.
- **Exceptions with a list of problems.** `SpeakerOverlapError` and `SplitError` keep the list in `.problems`, so callers (and tests) can read each problem separately, while the message shows them all.
- **Boolean masks in pandas.** `df[mask]` keeps the rows where the mask is `True`; `~mask` flips it.
- **`itertools.combinations`** gives each unordered pair once.
- **Property-based testing (`hypothesis`).** Instead of a few hand-picked examples, the test describes the inputs (`st.integers(8, 40)` speakers, shares between 0.1 and 0.4, any seed), and hypothesis generates many cases. When a case fails, it shrinks it to the smallest failing example.

## Design choices

- **Split speakers, not rows.** That makes S1 hold by construction; the assertion double-checks it.
- **The assertion runs again in `write_split`.** Cheap, and it guards the last step before disk.
- **Stratify by the speaker's majority label,** and list mixed speakers rather than stop (Decision 5).
- **Refuse rather than fall back** when too few speakers exist to stratify (Decision 6).
- **The test set is fixed once per study** (Decision 1); seed 0 on a clean official split is the official split (Decision 2).
- **No Nkululeko reuse.** `Dataset.split_speakers` (`nkululeko/data/dataset.py:733`) draws with the global `random` state, is not stratified and asserts nothing.

## How to try it yourself

```bash
cd ~/code/nkululeko-autostudy
conda activate nkulu
python -m pytest tests/autostudy/test_splits.py -v
```

- `-v` (verbose) prints one line per test with PASSED or FAILED.

Expected: `20 passed`. The property test takes a few seconds, because it
runs 60 random cases.

See S1 catch the DementiaNet split:

```bash
python -c "
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.splits import load_official_parts, official_split
parts = load_official_parts(load_registry().get('dementianet'), {})
official_split(parts, 'speaker')
"
```

- `load_registry()` reads every registered dataset; `.get('dementianet')` picks one.
- `load_official_parts(..., {})` reads its three CSVs with no filters.
- `official_split` checks S1 and raises.

Expected: a `SpeakerOverlapError` ending with
`train and dev share 18 speakers: ...`. Only CSVs are read; no audio is
needed.

And the fix, one seed of the re-split:

```bash
python -c "
from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.splits import load_official_parts, resplit_train_dev
p = load_official_parts(load_registry().get('dementianet'), {})
s = resplit_train_dev(p['train'], p['dev'], p['test'], 'speaker', 'dementia', seed=0)
print(s.train.speaker.nunique(), s.dev.speaker.nunique(), s.test.speaker.nunique())
"
```

Expected: `93 23 25`: 116 pooled speakers become 93 for train and 23 for
dev, and the 25 test speakers are untouched.

## What the tests check

- **S1 checks:**
  - disjoint parts pass;
  - a shared speaker is caught in each of the three pairs, and the message names the pair and the speaker;
  - missing and empty speaker IDs are reported.
- **Building blocks:**
  - majority label with alphabetical ties, and the mixed-speaker list;
  - `split_by_speaker` keeps every row, is disjoint, and is stratified (2 + 2 of 4 held speakers);
  - same seed → same split, other seed → other split;
  - too few speakers → `SplitError` (two cases);
  - `held_count` rounding and limits.
- **Splits:**
  - a clean official split passes as seed 0 and a leaky one raises;
  - **the real DementiaNet split raises with exactly "train and dev share 18 speakers"**, and nothing about test;
  - the DementiaNet re-split keeps test unchanged, gives dev 23 speakers, loses no rows and passes S1;
  - `lock_test` gives the same test set for 20 seeds;
  - a pool that overlaps test is refused;
  - the seed lists.
- **Property test:** 60 random tables, shares and seeds. Every split is speaker-disjoint, and every file appears exactly once across train, dev and test. When the table is too small, a refusal is accepted, never a leak.
- **Files:**
  - filters, including an unknown column;
  - `write_split` round-trips exactly, hashes match, and writing twice gives the same result;
  - a different test set is never overwritten.
- **Not tested yet:**
  - the DementiaBank official split as seed 0. This comes with the compiler's golden files (F3b);
  - reading a `full_csv`. No registered dataset uses it with `speaker_resample` yet.

## Open questions

1. The plan's S4 sentence should say that the test set is fixed once per study. The proposed wording is at the end of the design file; abou updates the plan separately.
