"""arXiv Research Buddy CLI.

  python main.py --topic "retrieval-augmented generation"   # one digest
  python main.py --run-cron                                  # all digest_topics from config
  python main.py --list                                      # show saved digests
  python main.py --ui                                        # Streamlit app

Exit codes: 0 ok / 1 runtime error / 2 schema-unrecoverable.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _setup_logging() -> None:
    log_dir = ROOT / ".logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
    ]
    )


def run_topic(topic: str, cfg=None, client=None) -> int:
    from agent.loop import SchemaError, StepCapError, run_agent
    from agent.store import save_digest
    from config import load_config

    cfg = cfg or load_config(ROOT)
    try:
        digest = run_agent(topic, cfg=cfg, client=client)
    except SchemaError as exc:
        print(f"[schema] digest rejected after retries: {exc.last_error}")
        return 2
    except StepCapError as exc:
        print(f"[step-cap] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).error("run failed: %s: %s", type(exc).__name__, exc)
        print(f"[error] {type(exc).__name__}: {exc}")
        return 1
    path = save_digest(digest, cfg.data_dir)
    print(f"topic            : {digest.topic}")
    print(f"papers           : {len(digest.papers)}")
    for p in digest.papers:
        print(f"  - [{p.id}] {p.title[:70]}")
    print(f"why it matters   : {digest.why_this_matters[:140]}")
    print(f"saved            : {path}")
    return 0


def run_cron(cfg=None) -> int:
    from config import load_config

    cfg = cfg or load_config(ROOT)
    if not cfg.digest_topics:
        print("no digest_topics configured")
        return 1
    worst = 0
    for topic in cfg.digest_topics:
        print(f"=== digest: {topic} ===")
        worst = max(worst, run_topic(topic, cfg=cfg))
    return worst


def run_list() -> int:
    from agent.store import list_digests
    from config import load_config

    cfg = load_config(ROOT)
    digests = list_digests(cfg.data_dir)
    if not digests:
        print("no digests yet - run: python main.py --topic \"...\"")
        return 0
    for d in digests:
        print(f"{d.date}  {d.topic}  ({len(d.papers)} papers)")
    return 0


def run_ui() -> int:
    import subprocess

    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py")]
    print("starting UI:", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="arXiv Research Buddy - one-topic research agent")
    parser.add_argument("--topic", help="run the agent for one topic and save the digest")
    parser.add_argument("--run-cron", action="store_true", help="run all digest_topics (cron mode)")
    parser.add_argument("--list", action="store_true", help="list saved digests")
    parser.add_argument("--ui", action="store_true", help="launch the Streamlit UI")
    args = parser.parse_args(argv)

    _setup_logging()
    if args.topic:
        return run_topic(args.topic)
    if args.run_cron:
        return run_cron()
    if args.list:
        return run_list()
    if args.ui:
        return run_ui()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
