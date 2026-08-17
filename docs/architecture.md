# Architecture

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
           ┌───────────────────────┐
           │ Pydantic Digest schema│  validate → retry with error → hard fail
           └───────────┬───────────┘
                       ▼
           data/digests/YYYY-MM-DD-<topic-slug>.json   (atomic write)
                       │
                       ▼
                  Streamlit UI
```

## Modules

| Module | Role |
|---|---|
| `agent/loop.py` | the tool-use loop; step cap; error-as-tool-result; schema retry |
| `agent/schema.py` | `PaperLite` (tool out), `Paper`/`Digest` (deliverable), `digest_from_llm_text` |
| `agent/prompts.py` | system prompt + the exact output JSON contract |
| `agent/store.py` | append-only digest files + UI daily-run counter |
| `llm/client.py` | provider-agnostic contract: `ToolSpec`/`ToolCall`/`AssistantReply` |
| `llm/providers.py` | Gemini/Anthropic/OpenAI adapters + scriptable Stub (offline) |
| `tools/arxiv.py` | arXiv API wrappers; never raise, return `{"error": ...}` |
| `tools/cache.py` | JSON disk cache (sha256 key, TTL) |
| `tools/registry.py` | tool specs the LLM sees + never-raising dispatch |
| `main.py` | CLI: `--topic`, `--run-cron`, `--list`, `--ui` |
| `ui/app.py` | Streamlit: latest digests + Run now (daily cap) |

## Design decisions (ADRs)

1. **Internal message format + provider adapters** — the loop never sees SDK types; adapters (unit-tested offline) translate to Gemini/Anthropic/OpenAI wire formats. Adding a provider = one adapter.
2. **File store, not a DB** — digests are static JSON; the cron's git commit history is the audit log.
3. **`<date>-<slug>.json`, not `<date>.json`** — multi-topic runs (UI + cron) would collide on a single date.
4. **StubClient in prod code** — `provider: stub` runs the whole loop offline with zero keys: deterministic CI, safe demos.
5. **No REST API** — UI and CLI call `run_agent()` directly; HTTP would be v2 scope creep.
6. **Failures are data** — tool errors, invalid JSON, and step exhaustion are all structured outcomes the model or caller can reason over; the loop never crashes mid-flight.

## Failure modes

| Failure | Behavior |
|---|---|
| arXiv down / 429 | 3 attempts w/ backoff → `{"error": ...}` tool result → model adapts or reports |
| Model emits bad JSON | re-prompt with the validation error (max 2) → `SchemaError` (CLI exit 2) |
| Loop runaway | `max_steps` hard cap → `StepCapError` (CLI exit 1) |
| Missing API key | clear `MissingKeyError` with setup instructions |
| Public button abuse | in-app daily run cap (`ui.daily_run_cap`) |
