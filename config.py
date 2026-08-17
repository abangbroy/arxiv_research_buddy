"""App configuration: config.yaml + RAB_* env overrides (mirrors rag-chatbot's pattern)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent


@dataclass
class AppConfig:
    provider: str = "gemini"
    llm_model: str | None = None  # explicit override; else per-provider default from yaml
    gemini_model: str = "gemini-2.0-flash"
    anthropic_model: str = "claude-sonnet-4-5"
    openai_model: str = "gpt-4o-mini"
    max_steps: int = 8
    schema_retries: int = 2
    throttle_seconds: float = 3.0
    cache_ttl_hours: float = 24.0
    daily_run_cap: int = 10
    digest_topics: list[str] = field(
        default_factory=lambda: ["retrieval-augmented generation"]
    )
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    cache_dir: Path = ROOT / "data" / ".cache"

    @property
    def digests_dir(self) -> Path:
        return self.data_dir / "digests"

    def resolved_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return {
            "gemini": self.gemini_model,
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
        }.get(self.provider, self.gemini_model)


def _load_dotenv(root: Path) -> None:
    try:
        from dotenv import load_dotenv  # noqa: PLC0415

        load_dotenv(root / ".env")
    except ImportError:
        pass


def load_config(root: Path | None = None) -> AppConfig:
    root = root or ROOT
    _load_dotenv(root)
    cfg = AppConfig(root=root, data_dir=root / "data", cache_dir=root / "data" / ".cache")
    path = root / "config.yaml"
    if path.exists():
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            log.warning("config.yaml unreadable (%s); using defaults", type(exc).__name__)
            raw = {}
        llm = raw.get("llm") or {}
        agent = raw.get("agent") or {}
        tools = raw.get("tools") or {}
        ui = raw.get("ui") or {}
        cfg.provider = str(llm.get("provider", cfg.provider))
        cfg.gemini_model = str(llm.get("gemini_model", cfg.gemini_model))
        cfg.anthropic_model = str(llm.get("anthropic_model", cfg.anthropic_model))
        cfg.openai_model = str(llm.get("openai_model", cfg.openai_model))
        cfg.max_steps = int(agent.get("max_steps", cfg.max_steps))
        cfg.schema_retries = int(agent.get("schema_retries", cfg.schema_retries))
        cfg.throttle_seconds = float(tools.get("throttle_seconds", cfg.throttle_seconds))
        cfg.cache_ttl_hours = float(tools.get("cache_ttl_hours", cfg.cache_ttl_hours))
        cfg.daily_run_cap = int(ui.get("daily_run_cap", cfg.daily_run_cap))
        topics = raw.get("digest_topics")
        if isinstance(topics, list) and topics:
            cfg.digest_topics = [str(t) for t in topics if str(t).strip()]
    _apply_env(cfg)
    return cfg


def _apply_env(cfg: AppConfig) -> None:
    env = os.environ
    if v := env.get("RAB_LLM_PROVIDER"):
        cfg.provider = v
    if v := env.get("RAB_LLM_MODEL"):
        cfg.llm_model = v
    if v := env.get("RAB_MAX_STEPS"):
        cfg.max_steps = int(v)
    if v := env.get("RAB_THROTTLE_SECONDS"):
        cfg.throttle_seconds = float(v)
    if v := env.get("RAB_DAILY_RUN_CAP"):
        cfg.daily_run_cap = int(v)
    if v := env.get("RAB_TOPICS"):
        cfg.digest_topics = [t.strip() for t in v.split(",") if t.strip()]


def llm_api_key(cfg: AppConfig) -> str | None:
    name = {
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(cfg.provider)
    if name is None:  # stub
        return "stub"
    return os.environ.get(name) or None
