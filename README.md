# arXiv Research Buddy

**Give it a research topic — an LLM agent plans, searches arXiv with real tool calls, ranks the results, and publishes a structured, cited weekly digest.** Live demo: *(deploy the Streamlit UI to HF Spaces / Render and put the URL here)*

Built with **raw LLM tool-use, no framework** (no LangChain) — because that's how production agents are actually built (Claude Code / OpenCode / MCP). The mechanism stays visible and debuggable: `agent/loop.py` is a plain loop you can read in two minutes.

## The agent loop

```
                     ┌──────────────┐
   trigger ────────▶ │  run_agent() │  (CLI / UI button / cron all call this)
  (button/CLI/cron)  └──────┬───────┘
                            │
                   ┌────────▼─────────┐
                   │   AGENT LOOP     │  hand-rolled, no framework
                   │  (max_steps = 8) │  schema_retries = 2
                   └────────┬─────────┘
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
   ┌──────────┐      ┌──────────────┐   ┌───────────────────┐
   │   LLM    │◀────▶│ arxiv_search │   │ arxiv_get_abstract│
   │(tool-use)│      └──────┬───────┘   └─────────┬─────────┘
   └────┬─────┘             │                     │
        │          export.arxiv.org/api/query     │
        │          (3s throttle + 24h cache + backoff)
        └──────────────┬──────────────────────────┘
                       ▼
           Pydantic Digest schema  → validate → retry on fail
                       ▼
           data/digests/YYYY-MM-DD-<topic>.json → Streamlit UI
```

The model **decides** which tool to call and when to stop — a step cap (`max_steps`) and a schema retry path guarantee the loop can neither run away nor emit garbage.

## Tools

- `arxiv_search(query, max_results≤20)` — arXiv Atom search; returns typed paper metadata
- `arxiv_get_abstract(arxiv_id)` — full metadata for one paper

Failures return `{"error": ...}` as *tool results* the model reasons over — the loop never crashes on a broken upstream.

## Example digest

```json
{
  "topic": "retrieval-augmented generation",
  "date": "2026-08-16",
  "papers": [
    {
      "id": "2401.12345",
      "title": "Self-RAG: Learning to Retrieve and Generate Through Self-Reflection",
      "authors": ["N. Asai", "A. Aito"],
      "tldr": "Retrieves on demand and critiques its own generations via reflection tokens.",
      "why_it_matters": "Moves RAG from always-retrieve to retrieve-when-needed, improving factuality.",
      "url": "https://arxiv.org/abs/2401.12345"
    }
  ],
  "why_this_matters": "The field is converging on self-reflective retrieval..."
}
```

## Quickstart

```bash
git clone <this-repo> && cd arxiv-research-buddy
pip install -e ".[gemini,ui]"        # or ".[anthropic]" / ".[openai]"
cp .env.example .env                 # set GEMINI_API_KEY (or the key for your provider)
python main.py --topic "retrieval-augmented generation"
python main.py --ui                  # Streamlit: latest digests + Run now
```

No key? `RAB_LLM_PROVIDER=stub` runs the full loop offline with a deterministic stub agent — same code path, zero cost, useful for demos and CI.

## Commands

| Command | What it does |
|---|---|
| `python main.py --topic "..."` | run the agent once, save `data/digests/<date>-<slug>.json` |
| `python main.py --run-cron` | run every topic in `digest_topics` (used by the weekly workflow) |
| `python main.py --list` | show saved digests |
| `python main.py --ui` | launch the Streamlit UI |

Exit codes: `0` ok · `1` runtime/step-cap failure · `2` schema-unrecoverable.

## Weekly automation

`.github/workflows/weekly-digest.yml` runs Mondays 08:00 UTC: agent over `digest_topics` → commits new digest JSONs → the commit history *is* the proof it runs itself. Set `GEMINI_API_KEY` (or your provider's key) as a repo secret.

## How to add a tool

1. Write a typed function in `tools/` that **never raises** — return `{"error": ...}` on failure.
2. Register it in `tools/registry.py`: add a `ToolSpec` + a dispatch branch with pydantic-validated args.
3. Add a test with mocked HTTP.

That's it — the LLM sees the new tool automatically on the next run.

## Reliability

- arXiv etiquette: ≥3s between calls, 24h response cache, exponential backoff on 429/503
- Output guard: `Digest` pydantic schema; on violation the model gets the validation error and retries (max 2) — every retry is logged
- Loop guard: `max_steps` cap; tool crashes become tool results
- Public "Run now" button capped per day (`ui.daily_run_cap`)

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ --cov --cov-fail-under=80
ruff check .
```

The whole suite runs offline: scripted LLM transcripts, canned arXiv Atom fixtures, and a Stub provider — no keys, no network.

## Honesty note

Built with **raw tool-use (no agent framework)** on purpose: production agents are loops over tool calls you can inspect, log, and cap. A framework would hide exactly the part worth showing.

## Deploy (UI)

Free tier: HF Spaces or Streamlit Community Cloud — point them at `ui/app.py`, set your provider key as a Space secret, done. The weekly digest itself needs no server: GitHub Actions + committed JSON.

## License

MIT.
