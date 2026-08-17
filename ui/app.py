"""Streamlit UI: latest digests + ad-hoc topic run with live step log + daily cap."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent.store import list_digests, record_usage, usage_today  # noqa: E402
from config import load_config  # noqa: E402

cfg = load_config(ROOT)

st.set_page_config(page_title="arXiv Research Buddy", page_icon="arXiv", layout="centered")
st.title("arXiv Research Buddy")
st.caption(
    "A single-purpose agent: topic -> plan -> arXiv tool calls -> ranked, cited digest. "
    f"Provider: `{cfg.provider}` (stub mode runs the loop offline, no key needed)."
)


def render_digest(digest) -> None:
    st.subheader(digest.topic)
    st.caption(f"{digest.date} - {len(digest.papers)} papers")
    for p in digest.papers:
        st.markdown(
            f"**[{p.id}]({p.url})** {p.title}\n\n"
            f": {p.tldr}\n\n"
            f"*Why it matters:* {p.why_it_matters}"
        )
    st.info(digest.why_this_matters)


st.header("Latest digests")
digests = list_digests(cfg.data_dir)
if not digests:
    st.write("No digests yet - run one below or via `python main.py --run-cron`.")
for d in digests[:5]:
    with st.expander(f"{d.date} - {d.topic} ({len(d.papers)} papers)"):
        render_digest(d)

st.divider()
st.header("Run the agent now")
topic = st.text_input(
    "Topic", placeholder="e.g. retrieval-augmented generation", key="topic_input"
)
used, cap = usage_today(cfg.data_dir), cfg.daily_run_cap
st.caption(f"Runs today: {used}/{cap} (public abuse guard)")
if st.button("Run now", disabled=not topic.strip(), type="primary"):
    if used >= cap:
        st.error(f"Daily cap reached ({cap}). Try again tomorrow.")
        st.stop()
    from agent.loop import run_agent  # lazy: keeps page import light
    from agent.store import save_digest

    log_lines: list[str] = []
    with st.status("Running agent...", expanded=True) as status:
        try:
            digest = run_agent(
                topic.strip(),
                cfg=cfg,
                on_step=lambda step, msg: st.write(f"step {step}: {msg}"),
            )
            path = save_digest(digest, cfg.data_dir)
            record_usage(cfg.data_dir)
            status.update(label="Digest ready", state="complete")
        except Exception as exc:  # noqa: BLE001
            status.update(label="Agent failed", state="error")
            st.error(f"{type(exc).__name__}: {exc} - see .logs/app.log")
            st.stop()
    st.success(f"Saved: `{path.relative_to(ROOT)}`")
    render_digest(digest)
    st.rerun()
