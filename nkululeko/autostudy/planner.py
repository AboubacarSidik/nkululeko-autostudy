"""The LLM planner: a study prompt in plain language -> form and PLAN.md (F2b).

The LLM only reads language. It fills in the study form and writes the
plan's sections; it never writes INI text or code, and never sees audio or
scores. Its reply must follow a JSON Schema, and is always checked again
here: by pydantic (the form's own rules) and by the registry (dataset,
labels, columns). A reply with problems is asked again, with the problems
listed, up to ``max_attempts`` times.

No silent defaults: if the reply has open questions, ``plan`` returns no
form. The person answers the questions (``answers.md``) and runs the
planner again on the prompt plus answers (``prompt_with_answers``).
"""

import json
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from string import Template

from pydantic import BaseModel, Field, ValidationError

from nkululeko.autostudy.form import BALANCING_METHODS, STRICT, StudyForm, save_form
from nkululeko.autostudy.llm.backend import LLMBackend, LLMCall
from nkululeko.autostudy.registry import Registry, check_form
from nkululeko.autostudy.validate_values import (
    FEATURE_TYPE_PREFIXES,
    FEATURE_TYPES,
    MODEL_TYPES,
    SCALERS,
)

SCHEMA_NAME = "study_plan"
METRICS = ("acc", "uar", "j", "f1", "auc", "mcc")

# PLAN.md section headings, in order, for the PlanSections fields.
SECTION_TITLES = {
    "question": "Question",
    "data": "Data",
    "split": "Split",
    "features": "Features",
    "model": "Model",
    "balancing": "Balancing",
    "selection": "Feature selection",
    "metrics_and_seeds": "Metrics and seeds",
    "search": "Search",
}


class PlanSections(BaseModel):
    """The fixed sections of PLAN.md, as fields, so that none can be skipped."""

    model_config = STRICT
    question: str = Field(min_length=1)
    data: str = Field(min_length=1)
    split: str = Field(min_length=1)
    features: str = Field(min_length=1)
    model: str = Field(min_length=1)
    balancing: str = Field(min_length=1)
    selection: str = Field(min_length=1)
    metrics_and_seeds: str = Field(min_length=1)
    search: str = Field(min_length=1)
    assumptions: list[str]


class PlannerReply(BaseModel):
    """What the LLM must reply; its JSON Schema is sent with the request."""

    model_config = STRICT
    sections: PlanSections
    form: StudyForm | None
    questions: list[str]
    unsupported: list[str]


@dataclass
class PlanResult:
    """The planner's result (plan §5.3). ``form`` is None while questions are open."""

    form: StudyForm | None
    plan_md: str
    questions: list[str]
    unsupported: list[str]
    llm_log: list[LLMCall]


class PlannerError(Exception):
    """No usable reply after max_attempts; lists the last problems."""

    def __init__(self, problems: list[str], llm_log: list[LLMCall]) -> None:
        self.problems = problems
        self.llm_log = llm_log  # kept, so that failed calls are still counted
        super().__init__(
            f"no usable LLM reply after {len(llm_log)} attempts:\n  "
            + "\n  ".join(problems)
        )


def _dataset_lines(registry: Registry) -> str:
    """One line per dataset: name, description, labels, official split."""
    lines = []
    for name in registry.names():
        info = registry.get(name)
        meta = info.meta
        description = info.description.strip().rstrip(".")
        line = (
            f"- {name}: {description}. Labels: {meta.labels}. "
            f"Label column: {meta.label_column}. Speaker column: {meta.speaker_column}."
        )
        if meta.official_split is not None:
            split = meta.official_split
            line += f" Official split: train {split.train}, dev {split.dev}, test {split.test}."
        lines.append(line)
    return "\n".join(lines)


def system_prompt(registry: Registry) -> str:
    """The system prompt: prompts/plan_system.md with the lists filled in."""
    text = (
        resources.files("nkululeko.autostudy.llm")
        .joinpath("prompts/plan_system.md")
        .read_text(encoding="utf-8")
    )
    return Template(text).substitute(
        datasets=_dataset_lines(registry),
        model_types=", ".join(MODEL_TYPES),
        feature_types=", ".join(FEATURE_TYPES),
        feature_prefixes=", ".join(FEATURE_TYPE_PREFIXES),
        scalers=", ".join(SCALERS),
        balancing=", ".join(BALANCING_METHODS),
        metrics=", ".join(METRICS),
    )


def reply_problems(error: ValidationError) -> list[str]:
    """Lines like 'form.data.labels: <message>'; '(reply)' for the whole reply."""
    problems = []
    for item in error.errors():
        path = ".".join(str(part) for part in item["loc"])
        problems.append(f"{path or '(reply)'}: {item['msg']}")
    return problems


def check_reply(text: str, registry: Registry) -> tuple[PlannerReply | None, list[str]]:
    """Parse and check a reply. Returns (reply, []) or (None, problems)."""
    try:
        reply = PlannerReply.model_validate_json(text)
    except ValidationError as error:
        return None, reply_problems(error)
    if reply.form is None:
        if not reply.questions:
            return None, ["form: null is only allowed together with questions"]
        return reply, []
    problems = [f"form.{problem}" for problem in check_form(reply.form, registry)]
    if problems:
        return None, problems
    return reply, []


def retry_message(prompt: str, problems: list[str]) -> str:
    """The prompt again, with the problems of the previous reply."""
    listed = "\n".join(f"- {problem}" for problem in problems)
    return (
        f"{prompt}\n\n---\nYour previous reply could not be used:\n{listed}\n"
        "Reply again with the complete JSON object."
    )


def prompt_with_answers(prompt: str, answers: str) -> str:
    """The prompt plus the person's answers to the planner's questions."""
    return f"{prompt}\n\n---\nAnswers to your questions:\n{answers.strip()}"


def plan(
    prompt: str, backend: LLMBackend, registry: Registry, max_attempts: int = 3
) -> PlanResult:
    """Ask the LLM for a plan; ask again with the problems, up to max_attempts."""
    system = system_prompt(registry)
    schema = PlannerReply.model_json_schema()
    user = prompt
    log: list[LLMCall] = []
    for _ in range(max_attempts):
        answer = backend.complete_json(system, user, schema, SCHEMA_NAME)
        log.append(answer.call)
        reply, problems = check_reply(answer.text, registry)
        if reply is not None:
            break
        user = retry_message(prompt, problems)
    else:
        raise PlannerError(problems, log)
    # No silent defaults: while questions are open, there is no form.
    form = reply.form if not reply.questions else None
    return PlanResult(
        form, render_plan_md(reply), reply.questions, reply.unsupported, log
    )


def _bullets(items: list[str]) -> str:
    """A markdown list, or "None." for an empty list."""
    return "\n".join(f"- {item}" for item in items) if items else "None."


def render_plan_md(reply: PlannerReply) -> str:
    """PLAN.md: the fixed sections in order; the last three are always present."""
    title = reply.form.study.title if reply.form is not None else "draft"
    parts = [f"# Study plan: {title}"]
    for field, heading in SECTION_TITLES.items():
        parts.append(f"## {heading}\n\n{getattr(reply.sections, field).strip()}")
    parts.append(f"## Assumptions\n\n{_bullets(reply.sections.assumptions)}")
    parts.append(f"## Open questions\n\n{_bullets(reply.questions)}")
    parts.append(f"## Unsupported requests\n\n{_bullets(reply.unsupported)}")
    parts.append(
        "Requests that would break a safeguard are kept in the form as asked. "
        "The compiler corrects them and lists each correction in divergences.md."
    )
    return "\n\n".join(parts) + "\n"


def save_plan(result: PlanResult, out_dir: Path) -> list[Path]:
    """Write PLAN.md, form.yaml (if a form), questions.md (if questions), llm_calls.jsonl."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "PLAN.md"]
    written[0].write_text(result.plan_md, encoding="utf-8")
    if result.form is not None:
        save_form(result.form, out_dir / "form.yaml")
        written.append(out_dir / "form.yaml")
    if result.questions:
        text = (
            "# Questions\n\nAnswer each in answers.md, then run the planner again.\n\n"
        )
        (out_dir / "questions.md").write_text(
            text + _bullets(result.questions) + "\n", encoding="utf-8"
        )
        written.append(out_dir / "questions.md")
    lines = [json.dumps(asdict(call), sort_keys=True) for call in result.llm_log]
    (out_dir / "llm_calls.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(out_dir / "llm_calls.jsonl")
    return written
