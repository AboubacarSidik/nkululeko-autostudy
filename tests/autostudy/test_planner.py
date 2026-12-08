"""Tests for nkululeko/autostudy/planner.py (F2b: prompt -> form and PLAN.md).

The LLM replies come from recordings in tests/autostudy/recordings/, made
by make_hand_written.py (hand-written replies, Decision 5). No network.
If the system prompt or the schema changes, these tests fail with "no
recorded reply"; run make_hand_written.py again and review the diff.
"""

import json
import sys
from pathlib import Path

import pytest

from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.llm.backend import BackendError
from nkululeko.autostudy.llm.replay import ReplayBackend
from nkululeko.autostudy.planner import (
    SECTION_TITLES,
    PlannerError,
    PlannerReply,
    check_reply,
    plan,
    prompt_with_answers,
    save_plan,
    system_prompt,
)
from nkululeko.autostudy.registry import load_registry

HERE = Path(__file__).resolve().parent
RECORDINGS = HERE / "recordings"
REPO = HERE.parents[1]
EXAMPLE = REPO / "examples" / "autostudy" / "dementianet_form.yaml"

sys.path.insert(0, str(RECORDINGS))
import make_hand_written as hand  # noqa: E402  (the prompts used for recording)


@pytest.fixture(scope="module")
def registry():
    """The datasets in data/."""
    return load_registry()


def replay(name: str) -> ReplayBackend:
    """A backend answering from recordings/<name>.json."""
    return ReplayBackend(RECORDINGS / f"{name}.json")


def test_recordings_are_marked_hand_written():
    for path in RECORDINGS.glob("*.json"):
        assert json.loads(path.read_text())["source"] == "hand-written", path.name


def test_good_reply_gives_the_example_form_and_every_section(registry):
    result = plan(hand.PROMPT, replay("dementianet_good"), registry)
    assert result.form == load_form(EXAMPLE)
    assert result.questions == [] and result.unsupported == []
    assert len(result.llm_log) == 1
    for heading in list(SECTION_TITLES.values()) + [
        "Assumptions",
        "Open questions",
        "Unsupported requests",
    ]:
        assert f"\n## {heading}\n" in result.plan_md
    assert result.plan_md.startswith(
        "# Study plan: Dementia detection from Praat voice features"
    )


def test_questions_mean_no_form(registry, tmp_path):
    result = plan(hand.PROMPT_UNCLEAR, replay("questions"), registry)
    assert result.form is None
    assert len(result.questions) == 3
    written = save_plan(result, tmp_path)
    assert sorted(p.name for p in written) == [
        "PLAN.md",
        "llm_calls.jsonl",
        "questions.md",
    ]
    assert "Which classifier" in (tmp_path / "questions.md").read_text()
    assert "# Study plan: draft" in (tmp_path / "PLAN.md").read_text()


def test_unknown_dataset_is_asked_again(registry):
    result = plan(hand.PROMPT, replay("unknown_dataset_then_good"), registry)
    assert result.form == load_form(EXAMPLE)
    assert len(result.llm_log) == 2
    second = result.llm_log[1].request["user"]
    assert second.startswith(hand.PROMPT)
    assert "unknown dataset 'dementia_net'" in second


def test_three_bad_replies_raise(registry):
    with pytest.raises(PlannerError) as caught:
        plan(hand.PROMPT, replay("three_bad"), registry)
    assert len(caught.value.llm_log) == 3  # failed calls are still counted
    assert "unknown dataset 'dementia_net'" in str(caught.value)


def test_leaky_requests_are_kept_as_asked(registry):
    """Refusing or correcting is the compiler's job (F3), not the planner's."""
    result = plan(hand.PROMPT_LEAKY, replay("leaky"), registry)
    assert result.form.split.split_mode == "random"
    assert result.form.evaluation.choose_on == "test"
    assert result.form.evaluation.report == "best_seed"
    assert result.form.evaluation.seeds == 5
    assert result.unsupported == [
        "MFCC delta-deltas: no Nkululeko feature type computes them."
    ]
    assert "- MFCC delta-deltas" in result.plan_md
    assert "divergences.md" in result.plan_md


def test_save_plan_writes_the_form_and_the_calls(registry, tmp_path):
    result = plan(hand.PROMPT, replay("dementianet_good"), registry)
    written = save_plan(result, tmp_path)
    assert sorted(p.name for p in written) == [
        "PLAN.md",
        "form.yaml",
        "llm_calls.jsonl",
    ]
    assert load_form(tmp_path / "form.yaml") == load_form(EXAMPLE)
    calls = (tmp_path / "llm_calls.jsonl").read_text().splitlines()
    assert len(calls) == 1 and json.loads(calls[0])["structured"] == "json_schema"


def test_a_changed_prompt_needs_new_recordings(registry):
    with pytest.raises(BackendError, match="no recorded reply"):
        plan(hand.PROMPT + " ", replay("dementianet_good"), registry)


# --- Parts on their own -----------------------------------------------------------


def test_system_prompt_lists_datasets_and_allowed_values(registry):
    text = system_prompt(registry)
    assert "- dementianet: " in text and "- dementiabank: " in text
    assert "Official split: train dementianet_train.csv" in text
    assert "xgb" in text and "praat" in text and "smote" in text
    assert "$" not in text  # every placeholder was filled


def test_check_reply_problems(registry):
    reply, problems = check_reply("[]", registry)
    assert reply is None and problems[0].startswith("(reply): ")
    no_form = json.dumps(
        {"sections": hand.SECTIONS, "form": None, "questions": [], "unsupported": []}
    )
    assert check_reply(no_form, registry) == (
        None,
        ["form: null is only allowed together with questions"],
    )


def test_reply_schema_contains_the_form():
    schema = PlannerReply.model_json_schema()
    assert "StudyForm" in schema["$defs"]
    assert set(schema["required"]) == {"sections", "form", "questions", "unsupported"}


def test_prompt_with_answers():
    text = prompt_with_answers("Study X.", "1. dementianet\n")
    assert text == "Study X.\n\n---\nAnswers to your questions:\n1. dementianet"
