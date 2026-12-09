"""Tests for nkululeko/autostudy/proposer.py (F5a: the non-LLM proposers)."""

import pytest

from nkululeko.autostudy.manifest import Attempt
from nkululeko.autostudy.proposer import (
    CoordinateProposer,
    Proposer,
    RandomProposer,
    SpaceExhausted,
    untried_neighbours,
)
from nkululeko.autostudy.space import (
    Change,
    Proposal,
    apply_change,
    form_key,
    load_space,
    neighbours,
)


def tried(form, status: str = "ok", number: int = 0) -> Attempt:
    """An attempt that produced ``form`` (only form_key matters here)."""
    return Attempt(
        id=number,
        time="2026-12-09T00:00:00+00:00",
        form_hash="x",
        change="x",
        rationale="x",
        proposer="test",
        seeds=[0, 1, 2],
        status=status,
        metrics={},
        wall_s=0.0,
        ini_paths=[],
        log_paths=[],
        threads={},
        dimension=None,
        value=None,
        side_effects=[],
        seed_metrics=[],
        kept=False,
        parent_key=None,
        form_key=form_key(form),
        error=None,
    )


def history_of(form, changes, status="ok") -> list[Attempt]:
    """Attempts for the forms these changes give from ``form``."""
    space = load_space(form)
    return [
        tried(apply_change(form, change, space)[0], status, number)
        for number, change in enumerate(changes)
    ]


def draws(proposer, form, n: int) -> list[Change]:
    """n proposals from the same form with an empty history."""
    space = load_space(form)
    return [proposer.propose(form, space, []).change for _ in range(n)]


def test_both_proposers_follow_the_protocol():
    for proposer in (RandomProposer(0), CoordinateProposer()):
        assert isinstance(proposer.name, str)
        assert callable(proposer.propose)
    # A type checker would complain here if they didn't match Proposer.
    proposers: list[Proposer] = [RandomProposer(0), CoordinateProposer()]
    assert len(proposers) == 2


def test_random_is_reproducible_with_the_same_seed(v1_form):
    assert draws(RandomProposer(7), v1_form, 10) == draws(
        RandomProposer(7), v1_form, 10
    )


def test_random_differs_with_another_seed(v1_form):
    assert draws(RandomProposer(7), v1_form, 10) != draws(
        RandomProposer(8), v1_form, 10
    )


def test_random_returns_a_proposal_with_a_rationale(v1_form):
    proposal = RandomProposer(0).propose(v1_form, load_space(v1_form), [])
    assert isinstance(proposal, Proposal)
    assert proposal.rationale == "random draw"
    assert proposal.change in neighbours(v1_form, load_space(v1_form))


def test_random_never_proposes_a_tried_form(v1_form):
    space = load_space(v1_form)
    every = neighbours(v1_form, space)
    # Mark all but two neighbours as tried, with mixed statuses.
    history = history_of(v1_form, every[:-2], status="inconclusive_budget")
    proposer = RandomProposer(3)
    for _ in range(20):
        change = proposer.propose(v1_form, space, history).change
        assert change in every[-2:]


def test_random_raises_when_everything_was_tried(v1_form):
    space = load_space(v1_form)
    history = history_of(v1_form, neighbours(v1_form, space))
    with pytest.raises(SpaceExhausted):
        RandomProposer(0).propose(v1_form, space, history)


def test_attempts_without_a_form_key_are_ignored(v1_form):
    """A change refused before it produced a form leaves form_key None."""
    space = load_space(v1_form)
    refused = tried(v1_form)
    refused.form_key = None
    assert untried_neighbours(v1_form, space, [refused]) == neighbours(v1_form, space)


def test_coordinate_follows_the_fixed_order(v1_form):
    space = load_space(v1_form)
    every = neighbours(v1_form, space)
    proposer = CoordinateProposer()
    history = []
    for expected in every:
        proposal = proposer.propose(v1_form, space, history)
        assert proposal.change == expected
        assert proposal.rationale == f"coordinate: next value of {expected.dimension}"
        history += history_of(v1_form, [expected])
    with pytest.raises(SpaceExhausted):
        proposer.propose(v1_form, space, history)


def test_coordinate_starts_with_the_feature_type(v1_form):
    space = load_space(v1_form)
    first = CoordinateProposer().propose(v1_form, space, []).change
    assert first == Change("features.feature_types", "os")


def test_coordinate_moves_on_from_a_new_current_form(v1_form):
    """After a kept change, the next proposal starts from the new form."""
    space = load_space(v1_form)
    kept, _ = apply_change(v1_form, Change("features.feature_types", "os"), space)
    history = history_of(v1_form, [Change("features.feature_types", "os")])
    # From the os form, going back to praat gives the baseline: tried too.
    history.append(tried(v1_form, number=99))
    first = CoordinateProposer().propose(kept, space, history).change
    assert first == Change("features.scale", "none")
