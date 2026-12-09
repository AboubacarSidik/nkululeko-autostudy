"""Proposers: who suggests the next change in the loop (F5a).

Every proposer has the same interface (``Proposer``): it gets the current
form, the search space and the history of search attempts, and returns one
``Proposal``. The history comes from attempts.jsonl only, which holds
validation scores only (F8), so no proposer can see a test score.

Two proposers need no LLM: ``RandomProposer`` draws an untried change at
random (with a seed, so it is reproducible) and ``CoordinateProposer`` tries
the dimensions and values in a fixed order. The LLM proposer comes in F5c.
"""

import random
from typing import Protocol

from nkululeko.autostudy.form import StudyForm
from nkululeko.autostudy.manifest import Attempt
from nkululeko.autostudy.space import (
    Change,
    Proposal,
    SearchSpace,
    apply_change,
    form_key,
    neighbours,
)


class SpaceExhausted(Exception):
    """Every single change from the current form was already tried."""


class Proposer(Protocol):
    """The interface every proposer has."""

    name: str

    def propose(
        self, form: StudyForm, space: SearchSpace, history: list[Attempt]
    ) -> Proposal:
        """Return the next change to try from ``form``."""
        ...


def untried_neighbours(
    form: StudyForm, space: SearchSpace, history: list[Attempt]
) -> list[Change]:
    """The neighbours of ``form`` whose resulting form was not tried yet.

    "Tried" means some attempt in the history produced the same form_key,
    whatever its status (ok, timeout, crash, ...). Raises SpaceExhausted if
    none is left.
    """
    tried = {attempt.form_key for attempt in history if attempt.form_key}
    untried = []
    for change in neighbours(form, space):
        new_form, _ = apply_change(form, change, space)
        if form_key(new_form) not in tried:
            untried.append(change)
    if not untried:
        raise SpaceExhausted("every single change from the current form was tried")
    return untried


class RandomProposer:
    """Draws an untried change uniformly at random, with a fixed seed."""

    name = "random"

    def __init__(self, seed: int) -> None:
        # Its own random generator, so the global random state doesn't matter.
        self.rng = random.Random(seed)

    def propose(
        self, form: StudyForm, space: SearchSpace, history: list[Attempt]
    ) -> Proposal:
        """A random untried neighbour. Raises SpaceExhausted if none is left."""
        change = self.rng.choice(untried_neighbours(form, space, history))
        return Proposal(change, "random draw")


class CoordinateProposer:
    """Tries the dimensions in space order, and each dimension's values in order."""

    name = "coordinate"

    def propose(
        self, form: StudyForm, space: SearchSpace, history: list[Attempt]
    ) -> Proposal:
        """The first untried neighbour. Raises SpaceExhausted if none is left."""
        change = untried_neighbours(form, space, history)[0]
        return Proposal(change, f"coordinate: next value of {change.dimension}")
