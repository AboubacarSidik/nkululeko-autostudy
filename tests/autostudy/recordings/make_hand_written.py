"""Make the hand-written planner recordings used by test_planner.py (F2b).

vLLM is not running yet, so the LLM replies here are written by hand in the
reply format (design F2, Decision 5). This script runs the real planner
with a backend that returns these replies in order, and records each call
with RecordingBackend. Every recorded request hash then matches the
current system prompt and schema.

Run it again after changing the system prompt, the schema or a reply:

    python tests/autostudy/recordings/make_hand_written.py

Each file is marked "source": "hand-written". Real recordings from vLLM
will replace them (source "<model>@<revision>").
"""

import json
from pathlib import Path

from nkululeko.autostudy.form import load_form
from nkululeko.autostudy.llm.backend import LLMCall, LLMReply, now, request_sha256
from nkululeko.autostudy.llm.replay import RecordingBackend
from nkululeko.autostudy.planner import PlannerError, plan
from nkululeko.autostudy.registry import load_registry

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODEL = "hand-written"

PROMPT = (
    "Detect dementia from speech on DementiaNet. Use the official "
    "speaker-disjoint split, Praat voice features scaled per speaker, and "
    "an XGBoost classifier without balancing. Report accuracy, UAR and "
    "Youden's J as mean and 95% CI over 20 seeds; choose settings on the "
    "validation set. No search."
)
PROMPT_UNCLEAR = "Detect dementia from speech with some voice features."
PROMPT_LEAKY = (
    "Detect dementia on DementiaNet with Praat features and an SVM. Split "
    "the recordings at random, 20% test, 20% dev, tune on the test set and "
    "report the best of 5 seeds. Also add MFCC delta-deltas."
)

SECTIONS = {
    "question": "Can Praat voice features separate speakers with dementia from speakers without it?",
    "data": "DementiaNet, label column dementia, labels dementia and nodementia; positive class dementia.",
    "split": "The official split (dementianet_train/val/test.csv).",
    "features": "Praat voice features, scaled per speaker.",
    "model": "XGBoost with default parameters.",
    "balancing": "None.",
    "selection": "No feature selection.",
    "metrics_and_seeds": "Accuracy, UAR and Youden's J; mean and 95% CI over 20 seeds; settings chosen on validation.",
    "search": "No search.",
    "assumptions": ["Feature ranking, if any, on training data only."],
}


class ScriptedBackend:
    """Returns the given reply texts in order, as if from an LLM."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def describe(self) -> dict:
        """No server: hand-written replies."""
        return {"server": "hand-written", "model": MODEL}

    def complete_json(
        self, system: str, user: str, schema: dict, schema_name: str
    ) -> LLMReply:
        """The next reply."""
        text = self.replies.pop(0)
        call = LLMCall(
            time=now(),
            server="hand-written",
            model=MODEL,
            revision=None,
            request_sha256=request_sha256(system, user, schema, MODEL),
            request={"system": system, "user": user, "schema_name": schema_name},
            response=text,
            tokens_in=None,
            tokens_out=None,
            latency_s=0.0,
            structured="json_schema",
        )
        return LLMReply(text, call)


def reply(form: dict | None, questions=(), unsupported=(), **sections) -> str:
    """A reply's JSON text."""
    return json.dumps(
        {
            "sections": {**SECTIONS, **sections},
            "form": form,
            "questions": list(questions),
            "unsupported": list(unsupported),
        }
    )


def record(name: str, prompt: str, replies: list[str]) -> None:
    """Run the planner over the replies and save the calls as <name>.json."""
    path = HERE / f"{name}.json"
    path.unlink(missing_ok=True)
    backend = RecordingBackend(ScriptedBackend(replies), path, source="hand-written")
    try:
        plan(prompt, backend, load_registry())
    except PlannerError:
        pass  # the "three bad replies" case
    print(f"wrote {path.relative_to(REPO)}")


def main() -> None:
    """Write every recordings file."""
    good = load_form(REPO / "examples" / "autostudy" / "dementianet_form.yaml")
    good = good.model_dump(mode="json")

    record("dementianet_good", PROMPT, [reply(good)])

    record(
        "questions",
        PROMPT_UNCLEAR,
        [
            reply(
                None,
                questions=[
                    "Which dataset should be used: dementiabank or dementianet?",
                    "Which voice features: e.g. praat or os (openSMILE)?",
                    "Which classifier should be used?",
                ],
            )
        ],
    )

    typo = json.loads(json.dumps(good))
    typo["data"]["dataset"] = "dementia_net"
    record("unknown_dataset_then_good", PROMPT, [reply(typo), reply(good)])

    record(
        "three_bad",
        PROMPT,
        ["not json at all", reply({"study": {}}), reply(typo)],
    )

    leaky = json.loads(json.dumps(good))
    leaky["split"] = {
        "split_mode": "random",
        "official_split": None,
        "test_share": 0.2,
        "dev_share": 0.2,
    }
    leaky["model"]["model_type"] = "svm"
    leaky["evaluation"].update(seeds=5, choose_on="test", report="best_seed")
    record(
        "leaky",
        PROMPT_LEAKY,
        [
            reply(
                leaky,
                unsupported=[
                    "MFCC delta-deltas: no Nkululeko feature type computes them."
                ],
                split="A random split of the recordings: 20% test, 20% dev.",
                assumptions=[
                    "A random split, tuning on test and the best seed were "
                    "asked for and are kept as asked."
                ],
            )
        ],
    )


if __name__ == "__main__":
    main()
