"""Headless tests for streamlit_app.py via Streamlit's AppTest (skipped if streamlit isn't installed)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def _widget(elements, label):
    matches = [e for e in elements if e.label == label]
    assert matches, f"no widget labelled {label!r}: {[e.label for e in elements]}"
    return matches[0]


def _run_rag(at: AppTest) -> AppTest:
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


def _sources(at: AppTest) -> list[str]:
    return [m.value.split("source=")[1] for m in at.markdown if "source=" in m.value]


def test_default_document_loads_even_from_another_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # `streamlit run /path/to/streamlit_app.py` from elsewhere
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "knowledge_base.txt" in at.markdown[0].value
    _run_rag(at)
    assert at.success[0].value.strip()
    assert all(s.startswith("knowledge_base.txt#") for s in _sources(at))


def test_markdown_upload_is_accepted_and_cited():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.file_uploader[0].allowed_type == [".txt", ".md"]
    at.file_uploader[0].upload(
        "notes.md", b"# Caching\n\nWe cache API responses for 10 minutes.", "text/markdown"
    ).run()
    _widget(at.text_input, "2) Ask a question").set_value("How long do we cache API responses?")
    _run_rag(at)
    assert _sources(at)[0] == "notes.md#0"
    assert "10 minutes" in at.success[0].value


def test_bm25_analyzer_is_only_enabled_when_bm25_is_used():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert _widget(at.selectbox, "BM25 Analyzer").disabled  # dense, no rerank: BM25 unused
    _widget(at.selectbox, "Retrieval").set_value("hybrid").run()
    assert not _widget(at.selectbox, "BM25 Analyzer").disabled


def test_stemmed_analyzer_runs_through_hybrid_and_lexical_rerank():
    at = AppTest.from_file(APP, default_timeout=60).run()
    _widget(at.selectbox, "Retrieval").set_value("hybrid")
    _widget(at.selectbox, "Reranker").set_value("lexical").run()
    _widget(at.selectbox, "BM25 Analyzer").set_value("stemmed").run()
    _run_rag(at)
    assert _sources(at)
