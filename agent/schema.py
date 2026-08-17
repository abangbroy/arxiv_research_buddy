"""Pydantic v2 schemas: tool output (PaperLite) and the deliverable (Paper, Digest)."""

from __future__ import annotations

import json
import re
from datetime import date

from pydantic import BaseModel, Field, ValidationError, field_validator


class PaperLite(BaseModel):
    """What the arXiv tools return to the model (metadata only, never full text)."""

    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    published: str = ""
    abstract: str = ""
    url: str = ""


class Paper(BaseModel):
    """One entry in the final digest."""

    id: str = Field(min_length=3, description="arXiv id exactly as returned by the tools")
    title: str = Field(min_length=3)
    authors: list[str] = Field(default_factory=list, max_length=10)
    tldr: str = Field(max_length=200, description="one-line TL;DR, <= 200 chars")
    why_it_matters: str = Field(min_length=10)
    url: str = Field(pattern=r"^https?://")


class Digest(BaseModel):
    topic: str = Field(min_length=1)
    date: str = Field(
        default_factory=lambda: date.today().isoformat(),
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    papers: list[Paper] = Field(default_factory=list, max_length=10)
    why_this_matters: str = Field(min_length=1)

    @field_validator("papers")
    @classmethod
    def _dedupe(cls, papers: list[Paper]) -> list[Paper]:
        seen: set[str] = set()
        out = []
        for p in papers:
            if p.id not in seen:
                seen.add(p.id)
                out.append(p)
        return out


class DigestParseError(ValueError):
    """The model's final message was not a valid Digest."""


def date_str() -> str:
    return date.today().isoformat()


def digest_from_llm_text(text: str) -> Digest:
    """Parse the model's final reply into a Digest.

    Tolerates markdown code fences and surrounding prose; raises DigestParseError
    with a compact reason on bad JSON or schema violations (drives the retry prompt).
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise DigestParseError("reply contained no JSON object")
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise DigestParseError(f"invalid JSON: {exc.msg} (pos {exc.pos})") from exc
    try:
        return Digest.model_validate(obj)
    except ValidationError as exc:
        raise DigestParseError("; ".join(_short_errors(exc))) from exc


def _short_errors(exc: ValidationError, limit: int = 4) -> list[str]:
    out = []
    for err in exc.errors()[:limit]:
        loc = ".".join(str(x) for x in err["loc"])
        out.append(f"{loc or 'root'}: {err['msg']}")
    return out or ["unknown validation error"]
