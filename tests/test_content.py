import json

import pytest

from repo2demo.analyzer import analyze
from repo2demo.content import SCENE_ORDER, _sentence, build_narrative, heuristic_narrative, readme_sections
from repo2demo.ingest import IngestError, resolve_source
from repo2demo.llm import LLM, extract_json


def test_heuristic_narrative(sample_repo):
    p = analyze(sample_repo)
    n = heuristic_narrative(p, duration=60)
    assert n.tagline.startswith("A tiny task tracker")
    titles = [f.title for f in n.features]
    assert "Fast CLI" in titles and "REST API" in titles
    assert any("pip install -e ." in s.command for s in n.getting_started)
    assert any("tasky add" in u.code for u in n.usage)
    assert [s.id for s in n.scenes][0] == "intro" and any(s.id.startswith("tour") for s in n.scenes)
    assert n.highlight and n.highlight.code.strip()
    assert n.components
    assert n.generated_by == "heuristic"


def test_sentence_never_leaves_fragments():
    text = "First sentence is here. Second sentence follows and is long enough. Third."
    out = _sentence(text, 6)
    assert out == "First sentence is here."
    assert _sentence("short", 10) == "short"


def test_readme_sections_setext():
    secs = readme_sections("Title\n=====\nintro\n\nUsage\n-----\nrun it\n")
    assert ("Usage", "run it") in secs


def test_extract_json_variants():
    assert extract_json('noise {"a": 1} trailing') == {"a": 1}
    assert extract_json('```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert extract_json('{"s": "brace } in string"}') == {"s": "brace } in string"}
    with pytest.raises(ValueError):
        extract_json("no json")


class FakeLLM(LLM):
    def __init__(self):
        super().__init__("anthropic", "fake-model")
        self.calls = []

    def complete(self, system, prompt, max_tokens=None):
        self.calls.append(prompt)
        if "Summarize each source file" in prompt:
            return json.dumps({"files": {"tasky/store.py": {"summary": "Persists tasks in SQLite.", "key_symbols": ["TaskStore"]}}})
        return json.dumps({
            "tagline": "Track tasks from CLI or HTTP",
            "summary": "Tasky manages tasks.",
            "problem": "Todo lists sprawl.",
            "audience": "Developers",
            "features": [{"title": "CLI", "description": "Add tasks."}, {"title": "API", "description": "JSON over HTTP."}],
            "components": [{"name": "Core", "responsibility": "Models and storage", "files": ["tasky/store.py", "nope.py"],
                            "depends_on": []},
                           {"name": "Web", "responsibility": "HTTP server", "files": ["web/server.js"], "depends_on": ["Core"]}],
            "data_flow": ["CLI parses args", "Store writes SQLite"],
            "tech_stack": ["Python", "SQLite"],
            "getting_started": [{"title": "Install", "command": "pip install -e ."}],
            "usage": [],
            "highlight": {"file": "tasky/store.py", "symbol": "TaskStore.add", "explanation": "Inserts a row."},
            "narration": {"intro": "Meet Tasky.", "outro": "Bye."},
        })


def test_llm_merge(sample_repo):
    p = analyze(sample_repo)
    n = build_narrative(p, FakeLLM(), duration=60)
    assert n.generated_by == "anthropic:fake-model"
    assert n.tagline == "Track tasks from CLI or HTTP"
    assert [c.name for c in n.components] == ["Core", "Web"]
    assert n.components[0].files == ["tasky/store.py"]  # hallucinated path dropped
    assert n.file_summaries["tasky/store.py"] == "Persists tasks in SQLite."
    assert n.highlight.symbol == "TaskStore.add" and n.highlight.explanation == "Inserts a row."
    assert n.scene("intro").narration == "Meet Tasky."
    assert n.scene("stats").narration  # heuristic fallback for scenes the LLM skipped


def test_llm_failure_falls_back(sample_repo):
    class Broken(FakeLLM):
        def complete(self, *a, **k):
            from repo2demo.llm import LLMError
            raise LLMError("boom")

    n = build_narrative(analyze(sample_repo), Broken(), duration=60)
    assert n.generated_by == "heuristic"
    assert n.warnings


def test_ingest_local_and_errors(sample_repo, tmp_path):
    src = resolve_source(str(sample_repo), tmp_path / "cache")
    assert src.root == sample_repo.resolve() and not src.is_remote
    with pytest.raises(IngestError):
        resolve_source(str(tmp_path / "missing" / "dir"), tmp_path / "cache")


def test_tour_follows_call_path(sample_repo):
    from repo2demo.content import build_tour
    p = analyze(sample_repo)
    tour = build_tour(p)
    assert tour[0].file == "tasky/cli.py" and tour[0].symbol == "main"
    assert tour[1].file == "tasky/store.py" and tour[1].linked  # cli.main calls TaskStore
    assert all(t.code and t.focus for t in tour)
    assert "tasky/cli.py" in tour[0].narration or "cli.py" in tour[0].narration


def test_english_helpers():
    from repo2demo.english import describe_action, intro_sentence, join_list
    assert describe_action("Insert a new task and return it.") == "inserts a new task and returns it"
    assert intro_sentence("Tasky", "A tiny task tracker") == "Tasky is a tiny task tracker."
    assert intro_sentence("express", "Fast, minimalist web framework") == "express is a fast, minimalist web framework."
    assert join_list(["a", "b", "c"]) == "a, b, and c"


def test_llm_tour_merge(sample_repo):
    class TourLLM(FakeLLM):
        def complete(self, system, prompt, max_tokens=None):
            if "Summarize each source file" in prompt:
                return super().complete(system, prompt, max_tokens)
            d = json.loads(super().complete(system, prompt, max_tokens))
            d["tour"] = [{"file": "tasky/store.py", "symbol": "TaskStore.add", "explanation": "Writes a row.",
                          "narration": "Adding a task writes a row to SQLite."},
                         {"file": "ghost.py", "symbol": "nope"}]
            return json.dumps(d)

    n = build_narrative(analyze(sample_repo), TourLLM(), duration=60)
    assert [t.symbol for t in n.tour] == ["TaskStore.add"]
    assert n.scene("tour1").narration == "Adding a task writes a row to SQLite."
