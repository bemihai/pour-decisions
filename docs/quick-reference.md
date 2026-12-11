# Pour Decisions - Quick Reference

> **Project version**: 0.15.0 — last verified 2026-12-11.
> Canonical operational reference for the current repository.

For an explanation of how indexing and retrieval work, see
[`pour-decisions-rag-pipeline.md`](pour-decisions-rag-pipeline.md).

## Bootstrap

Local development requires Python 3.12, `uv`, Node.js/npm, and Docker with Compose:

```bash
make install
cd frontend && npm install && cd ..
make chroma-up
make chroma-upload
make cellar-init      # Optional when cellar features are not needed
make dev-full
```

`.env.example` targets Compose (`CHROMA_HOST=chromadb`, `CHROMA_PORT=8000`). For commands running
on the host, set `CHROMA_HOST=localhost` and `CHROMA_PORT=8100`. Replace the
`EMBEDDING_MODEL` and `WINE_BOOKS_PATH` placeholders before indexing. See the
[root README](../README.md#first-run) for the minimal setup path and [Docker guide](../DOCKER.md)
for Compose deployment.

## Common Commands

### Local Development
```bash
make install          # Install Python dependencies with uv
make dev-full         # ChromaDB + FastAPI :8000 + Next.js :3000 (hot-reload)
make api              # FastAPI only on :8000 (auto-starts ChromaDB)
make frontend         # Next.js dev server on :3000
make run              # Production stack: build Next.js then start all
make dev-stop         # Kill processes on :8000 and :3000
make chroma-health    # Check ChromaDB status
```

### Docker Deployment
```bash
make up              # Start all services (ChromaDB + api + frontend)
make down            # Stop all services
make restart         # Restart services without rebuilding
make logs            # View logs
make logs-app        # View API logs
make logs-chroma     # View ChromaDB logs
make status          # Check service status
make build           # Rebuild images without using the build cache
make rebuild         # Stop, rebuild, and start services
make shell-app       # Open a shell in the API container
make shell-chroma    # Open a shell in the ChromaDB container
```

### ChromaDB Management
```bash
make chroma-up       # Start ChromaDB only
make chroma-down     # Stop ChromaDB
make chroma-health   # Check health status
make chroma-backup   # Backup ChromaDB data
make chroma-restore BACKUP_FILE=path/to/backup.tar.gz  # Restore from backup
make chroma-reset    # Complete reset (removes all data)
make chroma-upload   # Index wine books (incremental)
make chroma-reindex  # Force Chroma rebuild + atomic verified BM25 rebuild
make chroma-status   # Show index status
make chroma-stats    # Sampled collection statistics
make chroma-stats-exact # Exact configured-corpus JSON artifact
make chroma-quality-calibration # Generate chunk-quality diagnostics
```

### Wine Cellar Database
```bash
make cellar-init     # Initialize database
make cellar-info     # Show database stats
make cellar-backup   # Backup database
make cellar-restore  # Restore from backup (BACKUP_FILE=path)
make import-vivino   # Import Vivino CSV
make recalibrate-vivino-ratings # Preview personal Vivino rating recalibration
make import-ct       # Import CellarTracker
make sync            # Sync all sources
make web-cache-clear # Clear web search result cache
PYTHONPATH=. python3 -m src.database.migrations.create_declared_preferences # Existing DBs; back up first
PYTHONPATH=. python3 -m src.database.migrations.create_shopping_list # Existing DBs; back up first
PYTHONPATH=. uv run python -m src.database.migrations.create_chat_sessions \
  --db-path cellar-data/conversation_memory.db # Existing or initialized DB; back up first
```

Apply the Vivino recalibration only after creating a cellar backup:

```bash
make recalibrate-vivino-ratings RECALIBRATE_ARGS="--apply --backup-path backups/wine_cellar/wine_cellar_YYYYMMDD_HHMMSS.db"
```

### Declared Preferences

The single local taste profile can manage typed likes, dislikes, avoids, and a price ceiling in the
Preferences tab at `/taste-profile?tab=preferences`. The typed API is under
`/api/taste-profile/preferences`; taste-profile and recommendation tools read the stored values on
demand, while model calls never write them. The feature has no runtime feature flag. Existing
databases must be backed up and migrated with the command above while API, import, and sync writers
are stopped.

### Shopping List

Open `/cellar?tab=shopping-list` to manage local purchase intent. Add a wine from the local catalogue
or enter it manually, then edit quantity, priority, notes, or an optional HTTP(S) retailer link.
Wanted items can be marked Purchased and restored later. These actions never add, remove, or update
cellar bottles, and retailer links are displayed without being fetched or previewed.

Fresh databases include the Shopping List schema. For an existing database, stop API, import, and
sync writers; confirm the configured database path; run `make cellar-backup`; verify that backup;
then run the explicit migration command above. API startup does not migrate. After the first
Shopping List write, prefer reverting application code while retaining the additive table. Restoring
an older full-database backup discards every write made after that backup and requires an explicit
operator decision. See the [migration guide](../src/database/migrations/README.md#create_shopping_listpy).

### Saved Conversations

The chat sidebar manages server-owned Intelligent and RAG-only conversations. Mode is fixed for a
saved conversation; starting New or changing mode preserves earlier conversations. Public transcripts,
operation reconciliation, and intelligent checkpoints share the SQLite database configured by
`session_memory.db_path`. The browser's older `pour-decisions-chat` transcript remains a separate,
read-only legacy view until explicitly dismissed.

API startup validates saved-conversation schema version 1 but never migrates it. Before first use,
stop the API and every writer for the configured conversation database, create and verify a
WAL-consistent SQLite backup, then run the explicit migration shown above. Do not copy only the live
main database file. The complete command sequence, fresh-install initialization, validation, restore,
and rollback restrictions are in the
[migration guide](../src/database/migrations/README.md#create_chat_sessionspy).

Saved conversations and reconciliation records remain until explicit deletion; legacy 30-day thread
cleanup does not expire them. Rolling back code while keeping the upgraded database writable is not
safe. Restore only a verified pre-upgrade database together with its matching application revision,
and explicitly accept that every post-backup conversation-memory write will be lost. Once saved
conversations exist, prefer a forward fix. No checkpoint compaction or automatic saved-session expiry
is part of this release.

### Testing
```bash
make test            # Python tests with coverage + frontend tests
make test-unit       # Unit tests (including slow), excluding integration/eval; 80% coverage
make test-fast       # No coverage; excludes slow/integration/eval; stops at first failure
make test-fast TEST_PATH=tests/utils/test_config.py # Target a file or directory
make test-watch      # Python watch mode for continuous testing
make test-coverage   # Open HTML coverage report in browser
make format-check    # Check Black/isort formatting in src and tests
make format PYTHON_PATHS=src/path.py # Apply isort then Black to selected Python paths
make eval            # Eval harness (retrieval-only mode)
make eval-full       # Eval harness + Ragas scoring
make eval-report     # Compare latest eval result files
make eval-validate   # Check golden dataset for stale cellar-dependent items
make eval-curate     # Interactively curate ground-truth chunk IDs
make eval-phoenix    # Retrieval eval and push results to local Phoenix
make eval-phoenix-full # Full eval and push results to local Phoenix
make frontend-test   # Frontend unit tests (Vitest, exits after one pass)
cd frontend && npm run test:watch    # Frontend watch mode
cd frontend && npm run test:coverage # Frontend coverage report
```

Python test targets use `uv run --group test python` so the runner, coverage plugin, and watch tool
come from the project environment. `TEST_PATH` defaults to `tests/`; `test-unit` retains the global
coverage gate, so use `test-fast` for focused iteration. `test` runs all Python markers before frontend
tests and may require external services. `test-watch` also watches the full Python suite by default.

Formatting commands use the dev dependency group and the settings in `pyproject.toml`: Black at
120 columns and isort's Black profile at the same width. `PYTHON_PATHS` defaults to `src tests`.
Use `format-check` to inspect existing formatting debt without rewriting it; narrow `PYTHON_PATHS`
when applying formatting to avoid unrelated changes. These defaults do not target local environment
files. Install the development tools with `make install`.

## Implementation Entry Points

For the system overview, see [README.md](../README.md#architecture); for document extraction,
chunking, hybrid indexing, and retrieval transformations, see the [pipeline guide](pour-decisions-rag-pipeline.md).

- Agent execution: `src/agents/intelligent/agent.py`. Tool modules in `src/agents/tools/` define
  metadata composed by `catalog.py`; `ToolRegistry` constructs immutable readiness-filtered snapshots.
  Inspect the catalogue for the current tool list rather than maintaining another inventory here.
- Prompts: Markdown assets in `src/agents/prompts/`, with the intelligent prompt rendered through
  `src/agents/prompt_renderer.py` from its tool snapshot.
- Cellar persistence: Pydantic models in `src/database/models.py`, per-entity raw-SQL repositories
  in `src/database/repository/`, and standalone migrations in `src/database/migrations/`.
- Imports: `src/etl/` imports Vivino CSV and CellarTracker data through repositories with sync logging.
- Descriptions: `src/agents/description_service.py` generates and persists RAG-enhanced wine,
  producer, and grape descriptions on explicit request.
- API: `src/api/routes/` and `src/api/schemas/`; resources are initialized by the FastAPI lifespan
  and stored in `app.state`.
- Shared configuration/resources: `get_config()` in `src/utils/utils.py` and cached embedding models
  in `src/utils/resources.py`. Wine terminology dictionaries in `src/utils/terminology/` are loaded
  by `src/utils/terms.py` and re-exported through `src/utils/__init__.py`.
- Frontend: routes in `frontend/src/app/`, typed fetch wrappers in `frontend/src/lib/api.ts`,
  mirrored API types in `frontend/src/lib/types.ts`, and client stores in `frontend/src/stores/`.

## Port Configuration

| Service   | Local Port | Notes                              |
|-----------|------------|------------------------------------|
| Next.js   | 3000       | Frontend (dev and production)      |
| FastAPI   | 8000       | Backend REST API, `/docs` for Swagger |
| ChromaDB  | 8100       | Vector store (host port → container 8000) |
| Phoenix   | 6006       | Optional local observability UI and OTLP receiver |

## Environment Variables

Required for indexing:
```bash
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
WINE_BOOKS_PATH=/absolute/path/to/wine-books
CHROMA_HOST=localhost  # chromadb inside Compose
CHROMA_PORT=8100       # 8000 inside Compose
```

Required for generative requests:
```bash
OLLAMA_API_KEY=your_ollama_api_key
```

Optional for CellarTracker import:
```bash
CELLAR_TRACKER_USERNAME=your_username
CELLAR_TRACKER_PASSWORD=your_password
```

Optional for web search:
```bash
TAVILY_API_KEY=your_tavily_key
```

Optional runtime controls:

```bash
CORRECTIVE_RETRIEVAL_ENABLED=true
OBSERVABILITY_ENABLED=false
OBSERVABILITY_PROVIDER=phoenix
PHOENIX_ENDPOINT=http://localhost:6006/v1/traces
PHOENIX_ENDPOINT_DOCKER=http://phoenix:6006/v1/traces
PHOENIX_PROJECT_NAME=pour-decisions
POUR-DECISIONS_LOGLEVEL=1  # 0=NOTSET, 1=INFO, 2=DEBUG
```

`app_config.yml` owns runtime defaults and names `TAVILY_API_KEY` as the default web-search key.
`.env.example` is the public template; `.env` and `frontend/.env.local` are private local state.

Description generation web search controls (`app_config.yml`):
```yaml
description_generation:
  enable_web_search: true

web_search:
  default_market: Romania  # used when a price request does not name another country
  auto_fallback: false  # opt-in low-confidence RAG fallback
  price_extraction:
    max_urls: 3  # maximum candidates in the single retailer-page fallback batch
    timeout_seconds: 10  # extraction deadline within the slow-tool budget
```

Note: DescriptionService and automatic RAG fallback share the cached web-search service and read
the API key env var name from `web_search.tavily.api_key_env` (default `TAVILY_API_KEY`). Automatic
fallback fails safe and leaves book results unchanged when the key or provider is unavailable.
Specialized price searches target `web_search.default_market` unless the user names another market.
They retain market-specific evidence for 24 hours, accept an explicit refresh request, and expose a
retail price only when the retailer-page content supports the wine, requested vintage, availability,
currency, package quantity, and source URL.
When same-call page content is missing, an uncached price search may issue one bounded Tavily
extraction batch for eligible candidates. Enriched results use the same 24-hour cache, while an
explicit refresh replaces both search and extraction evidence. Extraction failures remain
unverified instead of failing the complete price request.

## Tool Registry Diagnostics

The intelligent agent binds a readiness-filtered tool snapshot during construction. Inspect the
complete catalogue, current prerequisite readiness, and the default cloud agent's startup
selection with:

```bash
curl http://localhost:8000/api/tools
```

Readiness results are cached by shared prerequisite. Configure the cache TTL in `app_config.yml`:

```yaml
agents:
  guardrails:
    call_budget:
      enabled: true
      max_llm_calls_per_query: 5
      max_graph_steps_per_query: 30
    loop_detection:
      enabled: true
    relevance:
      enabled: true
    tool_execution:
      enabled: true
      max_concurrent_calls: 4
      timeout_seconds:
        fast: 10
        slow: 30
      retry:
        enabled: true
        max_attempts: 2
        delay_seconds: 0.1
        min_remaining_seconds: 1.0
        allowed_cost_classes:
          - free
  tool_registry:
    health_check_ttl_seconds: 60
    enable_web_search_tools: true
```

`enable_web_search_tools` allows the intelligent agent to bind the general, price, and review search
tools when the configured provider credentials are available. The checked-in default is `true`;
without `TAVILY_API_KEY`, readiness checks keep the tools unavailable and no provider call is made.
Set the switch to `false` to disable agent-initiated Tavily calls explicitly. Description generation
and automatic RAG fallback retain their separate controls. Restart or reconstruct the agent after
changing the switch or credentials so it binds a fresh tool snapshot.

Readiness refreshes do not hot-swap tools on an existing agent. Restart or deliberately reconstruct
the agent to bind a new snapshot.

Run the local preflight for the full-versus-core tool portfolio experiment without provider calls:

```bash
uv run python -m src.eval.scripts.tool_portfolio_pair estimate
```

The capture command requires an explicit SDK call cap and meter path. All tool executions are local
deterministic stubs, so the paired capture can measure model selection without calling Tavily,
Chroma, or cellar storage.

The M9A guardrail flags and M9B tool-execution policy are independent controls. Safe tool-error
normalization and final-answer sanitization are mandatory and cannot be disabled by configuration.

The production chat route is asynchronous. Intelligent mode awaits `WineAgent.ainvoke()` directly;
RAG-only mode awaits `execute_production_rag_async()` using lifespan-owned Chroma and retrieval
resources. Intelligent requests can also use `POST /api/chat/stream`, which emits bounded safe tool
status and one finalized response over SSE while reusing the same execution lifecycle. Streaming is
enabled in the current project configuration and can be disabled explicitly:

```yaml
streaming:
  enabled: true
```

The frontend falls back to `POST /api/chat/` only for the explicit pre-execution disabled or
unsupported-mode responses. It does not automatically replay interrupted streams. M9B deadlines
start before per-worker admission and apply to one intelligent-agent tool call, not the whole
request. Timed-out bridged work may continue after the request stops waiting; see
[`src/agents/guardrails/README.md`](../src/agents/guardrails/README.md).

The intelligent agent's planning prompt checks all parts of a request and requires cellar evidence
for inventory claims. If a model ends without usable answer text, chat returns a sanitized retry
message; evaluation still counts that turn as failed. There is no production planner-executor mode.

Frontend environment (`.env.local` inside `frontend/`):
```bash
NEXT_PUBLIC_API_URL=http://localhost:8000/api   # default
```

## Observability (Phoenix)

Phoenix runs locally on `http://localhost:6006`.

Start/stop commands:
```bash
make phoenix
make phoenix-down
```

Trace correlation tips:
- Filter by `agent_mode` (`intelligent`, `rag_only`)
- Filter by `request_id` to find one specific chat request
- Description jobs are tagged with `feature=description_generation`

If traces do not appear:
1. Confirm Phoenix is running (`make phoenix`, then open `http://localhost:6006`)
2. Confirm observability is enabled (`OBSERVABILITY_ENABLED=true`)
3. Confirm OTLP endpoint uses `/v1/traces`:
   - `PHOENIX_ENDPOINT=http://localhost:6006/v1/traces`
   - `PHOENIX_ENDPOINT_DOCKER=http://phoenix:6006/v1/traces`
4. Restart API after changing `.env`

## Directory Structure

```
chroma-data/          # ChromaDB persistent storage (mounted as volume)
  bm25_index.pkl      # BM25 keyword search index
  bm25_index.meta.json # Chroma/BM25 record-count and sorted-ID synchronization proof
  manifests/          # Incremental indexing manifests
cellar-data/          # Wine cellar SQLite database + web cache
  wine_cellar.db
  conversation_memory.db # Legacy memory plus saved conversations and checkpoints
  web_cache.db        # Web search result cache (Tavily)
frontend/             # Next.js app source
  src/components/     # React components
  src/lib/            # API client, types, utilities
  src/stores/         # Zustand state stores
archive/
  ui/                 # Archived Streamlit code (no longer active)
backups/
  chroma/             # ChromaDB backups
  conversations/      # Verified conversation-memory backups
  wine_cellar/        # Database backups
```

## Troubleshooting

### ChromaDB won't start
1. Check logs: `docker logs pour_decisions_chromadb`
2. Reset and restore: `make chroma-reset`, then `make chroma-restore BACKUP_FILE=...`

### Collection not found
1. Restore from backup: `make chroma-restore BACKUP_FILE=backups/chroma/chroma-backup-YYYYMMDD-HHMMSS.tar.gz`
2. Or repopulate: `make chroma-upload`

### Connection refused
1. Ensure ChromaDB is running: `make chroma-health`
2. Start if needed: `make chroma-up`
3. Wait for health check (up to 60 seconds)

### API not responding
1. Check FastAPI is running: `curl http://localhost:8000/health`
2. Check logs from `make api` or `make dev-full`
3. Verify `.env` keys are set

For subsystem-specific failures, follow the documentation map in the [root README](../README.md#documentation-map).
