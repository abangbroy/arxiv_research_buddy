"""Config loading: yaml defaults, env overrides, .env loading."""

from __future__ import annotations

from pathlib import Path

from config import load_config


def _write_yaml(root: Path, text: str) -> None:
    (root / "config.yaml").write_text(text, encoding="utf-8")


def test_defaults_without_yaml(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.provider == "gemini"
    assert cfg.max_steps == 8
    assert cfg.digest_topics == ["retrieval-augmented generation"]
    assert cfg.digests_dir == tmp_path / "data" / "digests"


def test_yaml_values(tmp_path):
    _write_yaml(
        tmp_path,
        """
llm:
  provider: anthropic
agent:
  max_steps: 4
tools:
  throttle_seconds: 5.0
digest_topics:
  - small language models
  - tool use
""",
    )
    cfg = load_config(tmp_path)
    assert cfg.provider == "anthropic"
    assert cfg.max_steps == 4
    assert cfg.throttle_seconds == 5.0
    assert cfg.digest_topics == ["small language models", "tool use"]


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("RAB_LLM_PROVIDER", "stub")
    monkeypatch.setenv("RAB_MAX_STEPS", "3")
    monkeypatch.setenv("RAB_TOPICS", "a, b ,c")
    cfg = load_config(tmp_path)
    assert cfg.provider == "stub"
    assert cfg.max_steps == 3
    assert cfg.digest_topics == ["a", "b", "c"]


def test_resolved_model_per_provider(tmp_path):
    _write_yaml(tmp_path, "llm:\n  provider: openai\n")
    cfg = load_config(tmp_path)
    assert cfg.resolved_model() == "gpt-4o-mini"
    cfg2 = load_config(tmp_path)
    cfg2.llm_model = "custom-model"
    assert cfg2.resolved_model() == "custom-model"
