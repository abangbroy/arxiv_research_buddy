"""Store + CLI: digest persistence, usage counter, run_topic/run_cron exit codes."""

from __future__ import annotations

import json

import tools.arxiv as ax
from agent.schema import digest_from_llm_text
from agent.store import list_digests, record_usage, save_digest, slugify, usage_today
from tests.conftest import make_digest_json


def test_slugify():
    assert slugify("Retrieval-Augmented Generation!") == "retrieval-augmented-generation"
    assert slugify("   ") == "digest"
    assert len(slugify("x" * 100)) == 40


def test_save_and_list_roundtrip(cfg, tmp_path):
    d1 = digest_from_llm_text(make_digest_json())
    path = save_digest(d1, cfg.data_dir)
    assert path.name == f"{d1.date}-{slugify(d1.topic)}.json"
    assert path.exists()

    loaded = list_digests(cfg.data_dir)
    assert len(loaded) == 1
    assert loaded[0].topic == d1.topic


def test_same_topic_same_day_overwrites(cfg):
    d = digest_from_llm_text(make_digest_json())
    save_digest(d, cfg.data_dir)
    d2 = d.model_copy(update={"why_this_matters": "updated"})
    save_digest(d2, cfg.data_dir)
    assert len(list_digests(cfg.data_dir)) == 1


def test_list_skips_corrupt_files(cfg):
    digests_dir = cfg.data_dir / "digests"
    digests_dir.mkdir(parents=True)
    (digests_dir / "2099-01-01-broken.json").write_text("{not json", encoding="utf-8")
    save_digest(digest_from_llm_text(make_digest_json()), cfg.data_dir)
    assert len(list_digests(cfg.data_dir)) == 1


def test_usage_counter_resets_per_day(cfg):
    assert usage_today(cfg.data_dir) == 0
    record_usage(cfg.data_dir)
    record_usage(cfg.data_dir)
    assert usage_today(cfg.data_dir) == 2
    # forge a stale (yesterday) counter file
    usage_file = cfg.data_dir / ".usage.json"
    usage_file.write_text(json.dumps({"date": "2000-01-01", "count": 50}), encoding="utf-8")
    assert usage_today(cfg.data_dir) == 0


def test_run_topic_writes_digest_and_exits_zero(cfg, atom_text, monkeypatch, capsys):
    monkeypatch.setattr(ax, "_http_get", lambda url, params: atom_text)
    import main as cli
    from llm.providers import StubClient

    code = cli.run_topic("retrieval-augmented generation", cfg=cfg, client=StubClient())
    out = capsys.readouterr().out
    assert code == 0
    assert "saved" in out
    from agent.schema import date_str

    topic = "retrieval-augmented generation"
    expected = cfg.data_dir / "digests" / f"{date_str()}-{slugify(topic)}.json"
    assert expected.exists()


def test_run_topic_schema_failure_exits_two(cfg, monkeypatch, capsys):
    import main as cli
    from llm.client import AssistantReply
    from tests.conftest import ScriptedClient

    always_bad = AssistantReply(text=json.dumps({"topic": "x", "papers": "nope"}))
    monkeypatch.setattr(ax, "_http_get", lambda url, params: "<feed></feed>")
    client = ScriptedClient([always_bad, always_bad, always_bad, always_bad])
    code = cli.run_topic("anything", cfg=cfg, client=client)
    assert code == 2
    assert "schema" in capsys.readouterr().out


def test_run_cron_iterates_topics(cfg, atom_text, monkeypatch, capsys):
    monkeypatch.setattr(ax, "_http_get", lambda url, params: atom_text)
    import main as cli

    cfg.digest_topics = ["topic one", "topic two"]
    code = cli.run_cron(cfg=cfg)
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("topic            :") == 2


def test_list_command(cfg, capsys):
    import main as cli

    save_digest(digest_from_llm_text(make_digest_json()), cfg.data_dir)
    assert cli.run_list() == 0


def test_main_dispatch(capsys):
    import main as cli

    assert cli.main(["--list"]) == 0
    assert cli.main([]) == 0  # no flags -> help, exit 0
