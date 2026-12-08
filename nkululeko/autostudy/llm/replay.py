"""Recorded LLM replies: replay them in tests, record them by hand (F2a).

A recordings file is JSON:

    {"source": "hand-written" or "<model>@<revision>",
     "model": "<model name used in the request hash>",
     "calls": [<LLMCall as a dict>, ...]}

``ReplayBackend`` never opens a network connection. It finds the reply
whose ``request_sha256`` matches the request. A changed prompt gives a new
hash and fails loudly, so recordings can't silently go stale.
"""

import json
from dataclasses import asdict
from pathlib import Path

from nkululeko.autostudy.llm.backend import (
    BackendError,
    LLMBackend,
    LLMCall,
    LLMReply,
    request_sha256,
)


def load_recordings(path: Path) -> dict:
    """Read a recordings file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ReplayBackend:
    """Answers from a recordings file, never from a server."""

    def __init__(self, path: Path) -> None:
        """Load the recordings; replies are looked up by request hash."""
        self.path = Path(path)
        data = load_recordings(self.path)
        self.source = data["source"]
        self.model = data["model"]
        # Several calls may share a hash (the same request asked twice);
        # they are replayed in the order they were recorded.
        self.calls: dict[str, list[LLMCall]] = {}
        for record in data["calls"]:
            call = LLMCall(**record)
            self.calls.setdefault(call.request_sha256, []).append(call)
        self.used: dict[str, int] = {}

    def describe(self) -> dict:
        """The recordings file and their source, in place of a server."""
        return {
            "server": f"replay:{self.path.name}",
            "model": self.model,
            "source": self.source,
        }

    def complete_json(
        self, system: str, user: str, schema: dict, schema_name: str
    ) -> LLMReply:
        """The recorded reply for this request, or BackendError naming its hash."""
        digest = request_sha256(system, user, schema, self.model)
        recorded = self.calls.get(digest, [])
        index = self.used.get(digest, 0)
        if index >= len(recorded):
            raise BackendError(
                f"no recorded reply for request {digest} in {self.path.name} "
                f"({len(recorded)} recorded, {index} used); re-record if the "
                "prompt or schema changed"
            )
        self.used[digest] = index + 1
        call = recorded[index]
        return LLMReply(call.response, call)


class RecordingBackend:
    """Passes calls to a live backend and appends each to a recordings file.

    For recording real replies by hand, e.g. from vLLM; never used in CI.
    """

    def __init__(self, inner: LLMBackend, path: Path, source: str) -> None:
        """inner: the live backend; source: e.g. "<model>@<revision>"."""
        self.inner = inner
        self.path = Path(path)
        self.source = source

    def describe(self) -> dict:
        """The live backend's description."""
        return self.inner.describe()

    def complete_json(
        self, system: str, user: str, schema: dict, schema_name: str
    ) -> LLMReply:
        """Ask the live backend, then save the call."""
        reply = self.inner.complete_json(system, user, schema, schema_name)
        if self.path.exists():
            data = load_recordings(self.path)
        else:
            model = self.inner.describe()["model"]
            data = {"source": self.source, "model": model, "calls": []}
        data["calls"].append(asdict(reply.call))
        text = json.dumps(data, indent=2, ensure_ascii=False)
        self.path.write_text(text + "\n", encoding="utf-8")
        return reply
