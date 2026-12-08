"""A manual test against a real LLM server. Never run in CI.

Skipped unless AUTOSTUDY_LIVE=1. It sends one planning request to the
server in AUTOSTUDY_LLM_BASE_URL (default: local vLLM) with the model in
AUTOSTUDY_LLM_MODEL, e.g. to check a new model:

    AUTOSTUDY_LIVE=1 AUTOSTUDY_LLM_MODEL=Qwen/Qwen3-8B \
        pytest tests/autostudy/live/test_live_vllm.py -s
"""

import os

import pytest

from nkululeko.autostudy.llm.backend import settings_from_env
from nkululeko.autostudy.llm.openai_compat import OpenAICompatBackend
from nkululeko.autostudy.planner import plan
from nkululeko.autostudy.registry import load_registry

pytestmark = pytest.mark.skipif(
    os.environ.get("AUTOSTUDY_LIVE") != "1", reason="live LLM test: AUTOSTUDY_LIVE=1"
)

PROMPT = (
    "Detect dementia from speech on DementiaNet with the official split, "
    "Praat features scaled per speaker and XGBoost, no balancing. Report "
    "accuracy, UAR and Youden's J over 20 seeds, choosing on validation. "
    "No search."
)


def test_live_plan():
    backend = OpenAICompatBackend(settings_from_env())
    result = plan(PROMPT, backend, load_registry())
    print(result.plan_md)
    print("questions:", result.questions, "unsupported:", result.unsupported)
    print("calls:", [(c.structured, c.tokens_in, c.tokens_out) for c in result.llm_log])
    assert result.form is not None or result.questions
