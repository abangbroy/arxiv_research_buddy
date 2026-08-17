"""Digest schema: validation, output-contract parsing, retry-trigger detection."""

from __future__ import annotations

import pytest

from agent.schema import Digest, DigestParseError, Paper, digest_from_llm_text


def valid_payload(**over):
    payload = {
        "topic": "retrieval-augmented generation",
        "date": "2026-08-16",
        "papers": [
            {
                "id": "2401.12345",
                "title": "Self-RAG",
                "authors": ["A. Author"],
                "tldr": "Retrieval on demand with self-reflection.",
                "why_it_matters": "Improves factuality of generated answers.",
                "url": "https://arxiv.org/abs/2401.12345",
            }
        ],
        "why_this_matters": "The field is converging on reflection.",
    }
    payload.update(over)
    return payload


def test_valid_digest():
    d = Digest.model_validate(valid_payload())
    assert d.papers[0].id == "2401.12345"
    assert d.date == "2026-08-16"


def test_tldr_over_200_chars_rejected():
    bad = valid_payload()
    bad["papers"][0]["tldr"] = "x" * 201
    with pytest.raises(ValueError):
        Digest.model_validate(bad)


def test_bad_url_and_date_rejected():
    bad = valid_payload()
    bad["papers"][0]["url"] = "not-a-url"
    with pytest.raises(ValueError):
        Digest.model_validate(bad)
    bad2 = valid_payload(date="16-08-2026")
    with pytest.raises(ValueError):
        Digest.model_validate(bad2)


def test_duplicate_papers_deduped():
    payload = valid_payload()
    payload["papers"] = payload["papers"] * 2
    d = Digest.model_validate(payload)
    assert len(d.papers) == 1


def test_from_llm_text_with_fences_and_prose():
    text = (
        "Here is your digest:\n```json\n"
        + __import__("json").dumps(valid_payload())
        + "\n```\nLet me know if you want more."
    )
    d = digest_from_llm_text(text)
    assert d.topic == "retrieval-augmented generation"


def test_from_llm_text_no_json_raises():
    with pytest.raises(DigestParseError, match="no JSON"):
        digest_from_llm_text("I could not find anything, sorry.")


def test_from_llm_text_schema_violation_names_field():
    bad = valid_payload()
    bad["papers"][0]["tldr"] = "y" * 500
    with pytest.raises(DigestParseError, match="tldr"):
        digest_from_llm_text(__import__("json").dumps(bad))


def test_paper_min_constraints():
    with pytest.raises(ValueError):
        Paper(id="1", title="t", why_it_matters="short", url="https://x.dev/1")
