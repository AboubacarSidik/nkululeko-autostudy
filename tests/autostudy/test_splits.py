"""Tests for nkululeko/autostudy/splits.py (S1: speaker-disjoint splits, S4: seeds)."""

from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nkululeko.autostudy.registry import load_registry
from nkululeko.autostudy.splits import (
    SpeakerOverlapError,
    SplitError,
    apply_filters,
    assert_speaker_disjoint,
    check_speaker_ids,
    final_seeds,
    held_count,
    load_official_parts,
    lock_test,
    mixed_label_speakers,
    official_split,
    permutation_seeds,
    resplit_train_dev,
    search_seeds,
    seed_split,
    sha256_file,
    shared_speakers,
    speaker_labels,
    split_by_speaker,
    write_split,
)

REPO = Path(__file__).resolve().parents[2]


def make_table(n_speakers: int, rows_per_speaker: int = 2) -> pd.DataFrame:
    """A synthetic table: speakers s00, s01, ...; even speakers 'a', odd 'b'."""
    rows = []
    for i in range(n_speakers):
        for j in range(rows_per_speaker):
            rows.append(
                {
                    "file": f"s{i:02d}_{j}.wav",
                    "speaker": f"s{i:02d}",
                    "label": "a" if i % 2 == 0 else "b",
                }
            )
    return pd.DataFrame(rows)


def speakers(df: pd.DataFrame) -> set:
    """The set of speaker IDs in a table."""
    return set(df["speaker"])


# --- S1 checks ----------------------------------------------------------------


def test_disjoint_parts_pass():
    df = make_table(6)
    parts = {
        "train": df[df.speaker.isin(["s00", "s01"])],
        "dev": df[df.speaker.isin(["s02", "s03"])],
        "test": df[df.speaker.isin(["s04", "s05"])],
    }
    assert_speaker_disjoint(parts, "speaker")
    assert shared_speakers(parts, "speaker") == {}


@pytest.mark.parametrize("pair", [("train", "dev"), ("train", "test"), ("dev", "test")])
def test_every_pair_of_parts_is_checked(pair):
    df = make_table(6)
    parts = {
        "train": df[df.speaker.isin(["s00", "s01"])],
        "dev": df[df.speaker.isin(["s02", "s03"])],
        "test": df[df.speaker.isin(["s04", "s05"])],
    }
    first, second = pair
    leak = parts[first][parts[first].speaker == parts[first].speaker.iloc[0]]
    parts[second] = pd.concat([parts[second], leak])
    with pytest.raises(SpeakerOverlapError) as error:
        assert_speaker_disjoint(parts, "speaker")
    message = str(error.value)
    assert f"{first} and {second} share 1 speakers" in message
    assert leak.speaker.iloc[0] in message


def test_check_speaker_ids_reports_problems():
    df = make_table(4)
    assert check_speaker_ids(df, "speaker") == []
    assert check_speaker_ids(df, "spk") == ["no speaker column 'spk'"]
    df.loc[0, "speaker"] = None
    df.loc[1, "speaker"] = "  "
    assert check_speaker_ids(df, "speaker") == [
        "2 rows have no speaker ID in 'speaker'"
    ]


# --- Building blocks ----------------------------------------------------------


def test_speaker_labels_use_majority_and_ties_alphabetically():
    df = pd.DataFrame(
        {
            "speaker": ["x", "x", "x", "y", "y"],
            "label": ["b", "a", "b", "b", "a"],
        }
    )
    labels = speaker_labels(df, "speaker", "label")
    assert labels.to_dict() == {"x": "b", "y": "a"}
    assert mixed_label_speakers(df, "speaker", "label") == ["x", "y"]


def test_split_by_speaker_keeps_rows_and_is_stratified():
    df = make_table(20, rows_per_speaker=3)
    rest, held = split_by_speaker(df, "speaker", "label", 4, seed=0)
    assert len(rest) + len(held) == len(df)
    assert speakers(rest).isdisjoint(speakers(held))
    assert len(speakers(held)) == 4
    held_labels = speaker_labels(held, "speaker", "label").value_counts()
    assert held_labels.to_dict() == {"a": 2, "b": 2}


def test_split_by_speaker_seeds():
    df = make_table(20)
    _, held_0 = split_by_speaker(df, "speaker", "label", 4, seed=0)
    _, again_0 = split_by_speaker(df, "speaker", "label", 4, seed=0)
    _, held_1 = split_by_speaker(df, "speaker", "label", 4, seed=1)
    assert speakers(held_0) == speakers(again_0)
    assert speakers(held_0) != speakers(held_1)


def test_split_by_speaker_refuses_too_few_speakers():
    df = make_table(5)  # labels: a a a b b
    df.loc[df.speaker == "s03", "label"] = "a"  # now only s01 has label b
    with pytest.raises(SplitError, match="label 'b' has only 1 speaker"):
        split_by_speaker(df, "speaker", "label", 2, seed=0)
    with pytest.raises(SplitError, match="cannot both contain all 2 labels"):
        split_by_speaker(make_table(6), "speaker", "label", 1, seed=0)


def test_held_count():
    assert held_count(116, 0.2) == 23
    assert held_count(10, 0.01) == 1
    with pytest.raises(SplitError):
        held_count(2, 0.9)


# --- Splits -------------------------------------------------------------------


def test_official_split_passes_or_raises():
    df = make_table(6)
    parts = {
        "train": df[df.speaker.isin(["s00", "s01"])],
        "dev": df[df.speaker.isin(["s02", "s03"])],
        "test": df[df.speaker.isin(["s04", "s05"])],
    }
    split = official_split(parts, "speaker")
    assert (split.seed, split.source) == (0, "official")
    parts["dev"] = pd.concat([parts["dev"], parts["train"].iloc[:1]])
    with pytest.raises(SpeakerOverlapError):
        official_split(parts, "speaker")


@pytest.fixture(scope="module")
def dementianet():
    """The real DementiaNet CSVs (no audio is read)."""
    info = load_registry(REPO / "data").get("dementianet")
    return load_official_parts(info, {})


def test_dementianet_official_split_fails_s1(dementianet):
    with pytest.raises(SpeakerOverlapError) as error:
        official_split(dementianet, "speaker")
    assert error.value.problems[0].startswith("train and dev share 18 speakers")
    assert len(error.value.problems) == 1  # the test set is clean


def test_dementianet_resplit_keeps_test_and_dev_size(dementianet):
    train, dev, test = dementianet["train"], dementianet["dev"], dementianet["test"]
    split = resplit_train_dev(train, dev, test, "speaker", "dementia", seed=0)
    pd.testing.assert_frame_equal(split.test, test)
    assert split.dev["speaker"].nunique() == 23
    assert len(split.train) + len(split.dev) == len(train) + len(dev)
    assert split.source == "official_test+resplit"
    assert_speaker_disjoint(
        {"train": split.train, "dev": split.dev, "test": split.test}, "speaker"
    )


def test_lock_test_is_the_same_for_every_seed():
    df = make_table(30)
    pool, test = lock_test(df, "speaker", "label", 0.2, test_seed=0)
    assert test["speaker"].nunique() == 6
    for seed in final_seeds(20):
        split = seed_split(pool, test, "speaker", "label", 6, seed)
        assert split.test is test
        assert speakers(split.train).isdisjoint(speakers(test))


def test_seed_split_refuses_a_pool_that_overlaps_test():
    df = make_table(10)
    pool, test = df.iloc[:16], df.iloc[14:]  # speaker s07 is in both
    with pytest.raises(SpeakerOverlapError):
        seed_split(pool, test, "speaker", "label", 2, seed=0)


def test_seed_lists():
    assert search_seeds() == [0, 1, 2]
    assert final_seeds(20) == list(range(20))
    assert permutation_seeds() == list(range(10))


@settings(max_examples=60, deadline=None)
@given(
    n_speakers=st.integers(min_value=8, max_value=40),
    rows=st.integers(min_value=1, max_value=4),
    test_share=st.floats(min_value=0.1, max_value=0.4),
    dev_share=st.floats(min_value=0.1, max_value=0.4),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_parts_are_disjoint_and_complete(
    n_speakers, rows, test_share, dev_share, seed
):
    """S1 for random tables, shares and seeds: disjoint, nothing lost or doubled."""
    df = make_table(n_speakers, rows)
    try:
        pool, test = lock_test(df, "speaker", "label", test_share, test_seed=seed)
        n_dev = held_count(pool["speaker"].nunique(), dev_share)
        split = seed_split(pool, test, "speaker", "label", n_dev, seed)
    except SplitError as error:
        # Too few speakers to stratify: a refusal is fine, a leak is not.
        assert "cannot both contain" in str(error) or "only" in str(error)
        return
    parts = [split.train, split.dev, split.test]
    assert_speaker_disjoint(dict(zip(["train", "dev", "test"], parts)), "speaker")
    files = pd.concat(parts)["file"]
    assert sorted(files) == sorted(df["file"])


# --- Files --------------------------------------------------------------------


def test_apply_filters():
    df = make_table(4)
    assert set(apply_filters(df, {"label": ["a"]})["label"]) == {"a"}
    with pytest.raises(SplitError, match="task"):
        apply_filters(df, {"task": ["picture"]})


def test_write_split_round_trips_and_is_stable(tmp_path):
    df = make_table(20).astype(str)
    pool, test = lock_test(df, "speaker", "label", 0.2, test_seed=0)
    split = seed_split(pool, test, "speaker", "label", 4, seed=3)
    written = write_split(split, tmp_path, "speaker")
    assert sorted(p.name for p, _ in written.values()) == [
        "seed3_dev.csv",
        "seed3_train.csv",
        "test.csv",
    ]
    for part, (path, digest) in written.items():
        assert digest == sha256_file(path)
        back = pd.read_csv(path, dtype=str, keep_default_na=False)
        original = getattr(split, part).reset_index(drop=True)
        pd.testing.assert_frame_equal(back, original)
    again = write_split(split, tmp_path, "speaker")
    assert again == written


def test_write_split_never_overwrites_a_different_test_set(tmp_path):
    df = make_table(20)
    pool, test = lock_test(df, "speaker", "label", 0.2, test_seed=0)
    write_split(seed_split(pool, test, "speaker", "label", 4, 0), tmp_path, "speaker")
    other_pool, other_test = lock_test(df, "speaker", "label", 0.2, test_seed=1)
    other = seed_split(other_pool, other_test, "speaker", "label", 4, 0)
    with pytest.raises(SplitError, match="different test set"):
        write_split(other, tmp_path, "speaker")
