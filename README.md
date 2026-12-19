# Training Agent API

A fitness and nutrition coaching backend. A LangGraph orchestrator routes each chat message to a workout agent, a citation-enforcing nutrition RAG agent, or both. A multi-provider LLM fallback chain generates the answers. The repository also contains the evaluation harness used to measure each part, including its known limitations.

- **Stack:** Python 3.10–3.13, FastAPI, LangGraph, PostgreSQL + pgvector (Neon), fastembed
- **Live API:** https://training-agent-api.fastapicloud.dev (health: `/health`, readiness: `/ready`)
- **Entry point:** `api.app:app` (declared in `pyproject.toml`)

## Contents

1. [Architecture](#architecture)
2. [Multi-agent orchestration](#multi-agent-orchestration)
3. [Nutrition agent and RAG pipeline](#nutrition-agent-and-rag-pipeline)
4. [LLM fallback chain](#llm-fallback-chain)
5. [API surface](#api-surface)
6. [Repository layout](#repository-layout)
7. [Getting started](#getting-started)
8. [Evaluation](#evaluation)
9. [Testing and CI](#testing-and-ci)
10. [Known limitations](#known-limitations)

## Architecture

```mermaid
flowchart LR
    Client --> API["FastAPI (api/app.py)"]
    API --> Orch["LangGraph orchestrator (agent/orchestrator.py)"]
    Orch --> Fit["Fitness agent (adapter over agent/dispatcher.py + engine/)"]
    Orch --> Nut["Nutrition agent (agent/nutrition.py)"]
    Nut --> RAG["Retrieval (rag/) pgvector + FTS + reranker"]
    Nut --> LLM["LLM chain (agent/cloud_llm.py)"]
    Fit --> State["User stores (state/) PostgreSQL"]
    LLM --> P1["Groq"]
    LLM --> P2["OpenRouter"]
```

## Multi-agent orchestration

The graph (`agent/orchestrator.py`) owns routing and result aggregation. The domain agents stay independent and talk to the orchestrator only through validated Pydantic contracts.

```mermaid
flowchart TD
    S["START"] --> C["classify (keyword regex)"]
    C -->|fitness only| F["fitness"]
    C -->|nutrition only| N["nutrition"]
    C -->|both| F
    C -->|neither| A["aggregate: ask which area"]
    F -->|nutrition also selected| N
    F -->|otherwise| A
    N --> A
    A --> E["END: one AgentResult"]
```

- **Routing is deterministic.** `classify_request` matches fitness and nutrition keyword patterns. A message that matches both runs the fitness agent first and then the nutrition agent, in sequence. A message that matches neither gets a clarification question.
- **Pinning an agent.** `invoke(request, force=...)` sets the selection before the graph runs, so the classify step is skipped. The rest of the graph, including aggregation, is unchanged.
- **Contracts** (`agent/contracts.py`):
  - `AgentRequest`: `request_id`, `user_id`, `message` (max 1000 characters), optional `profile`, optional `today`.
  - `AgentResult`: `agent`, `status`, `message` (max 4000 characters), up to 20 `EvidenceReference` items, and a `metadata` dict.
  - `AgentStatus`: `ok`, `needs_clarification`, `refused`, `unavailable`, `error`.
- **Agent interface** (`agent/interfaces.py`): a `DomainAgent` protocol with a `name` and a `run(request) -> AgentResult` method. Transport concerns such as A2A, HTTP or queues are deliberately kept out of it.
- **Workout generation vs fitness RAG:** new workout programmes are built by the deterministic planner in `engine/program.py` from the structured exercise catalogue and the saved profile (goal, experience, equipment, limitations and session duration). The fitness knowledge RAG (`rag/hybrid.py`, called through `rag/safe_search.py`) is used by the retrieved general-fitness chat path; it is not currently called by `build_program` or `start_program`. Do not claim that retrieved fitness knowledge directly drives programme construction unless that integration is added and tested.
- **Fitness agent:** `FitnessAgentAdapter` wraps the existing dispatcher. It maps the legacy statuses (`needs_info`, `confirm`, `safety_caution`, `safety_urgent`, `out_of_scope`, and so on) onto `AgentStatus`. Any exception becomes `unavailable`. User stores are passed in through a closure, so no database handles go through the LLM or between agents.
- **Aggregation:** with one result, that result is returned. With two, the messages are combined under "Fitness:" and "Nutrition:" headings and the evidence is merged (capped at 20). The combined status is `ok` only if both are `ok`, `unavailable` if either is, and `needs_clarification` otherwise.
- **Per request:** `run_chat` in `api/app.py` builds the orchestrator for each authenticated request with that user's fitness handler and the shared LLM.

MCP and A2A are not implemented. The design documents in `docs/architecture/` defer both until agents become separately deployed services.

## Nutrition agent and RAG pipeline

**Retrieval** (`rag/nutrition_retrieval.py`, SQL in `sql/`):

- The nutrition corpus lives in its own table, `nutrition_knowledge` (550 chunks), separate from the fitness knowledge table.
- Embeddings: `BAAI/bge-small-en-v1.5` via fastembed. Indexes: pgvector HNSW on the embedding, a full-text (tsvector) index, and a source index.
- Modes: vector-only, hybrid with reciprocal rank fusion (RRF), and hybrid plus cross-encoder reranking. The reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) runs as a standalone service in `services/nutrition_reranker/`. If it is unavailable, retrieval falls back to RRF order.
- Ingestion (`nutrition_ingestion/`): PDF extraction, chunking and persistence. Install the optional `ingestion` extra to use it.

**Answering** (`agent/nutrition.py`):

1. Retrieve up to 5 chunks (from 30 candidates) and build a context capped at 9,000 characters.
2. Prompt the LLM to answer only from that evidence and to cite every factual claim with the supplied labels (`[S1]`, `[S2]`, ...).
3. Validate the reply. It must contain at least one label, and every label must be one that was supplied. Grouped labels such as `[S1, S3]` are expanded first.
4. If validation fails, retry once with a corrective instruction.
5. A short, number-free reply saying the sources are insufficient returns status `refused` (`insufficient_evidence`). Two failed attempts return `unavailable` with a fixed message. An uncited answer is never returned.

The request can also carry a small `TrainingContext`: sessions per week, whether today is a training day, and today's and the next session. Plain code builds it from the saved plan, and only when the nutrition agent will run. It appears in the prompt as a labelled section that must not be cited, and no text written by the fitness agent is passed along.

Each result carries `citation_validation`, `citation_attempts`, `citation_sources` and `served_by` (the provider and model that answered each attempt).

## LLM fallback chain

`agent/cloud_llm.py` and `agent/model_registry.py` implement a priority-ordered chain of three models across two providers:

| Priority | Provider | Model |
|---|---|---|
| 1 | Groq | `qwen/qwen3.8-27b` |
| 2 | OpenRouter | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| 3 | Groq | `openai/gpt-oss-20b` |

- **Cooldowns:** 429 puts a model on a 60 s cooldown and 5xx on 45 s. 401/403 puts the whole provider on 300 s. Other errors such as timeouts use 300 s. A truncated, empty or invalid-JSON reply moves to the next model without a cooldown.
- **Limits:** a 30 s overall deadline, per-call timeouts (default 8 s, capped by each model's configured timeout), and a 400–800 token reply budget.
- **Privacy:** health-limitation text is redacted before cloud calls unless `CLOUD_SHARE_LIMITATIONS=1`. Replies are cached for 6 hours (up to 500 entries), except for prompts containing a `FACTS:` block, the marker the LLM layer treats as profile data.
- **Modes:** `LLM_MODE=cloud` (default) uses `CloudOnlyLLM`, which raises `LLMUnavailable` when every model fails. `LLM_MODE=local` uses `HybridLLM` with a local model. In hybrid mode, streaming, structured and `FACTS:`-marked requests stay local.

## API surface

The app defines 35 routes in `api/app.py`. Interactive docs are available at `/docs` when the server is running.

| Area | Routes |
|---|---|
| Health | `GET /health`, `GET /ready` |
| Auth | `POST /v1/auth/register`, `/login`, `/refresh`, `/logout` |
| Chat | `POST /v1/chat`, `/v1/chat/stream`, `/v1/chat/confirm` |
| Profile and account | `GET`/`PUT /v1/profile`, `GET /v1/account/export`, `DELETE /v1/account` |
| Sync | `GET`/`POST /v1/sync` |
| Exercises | `GET /v1/exercises`, `/v1/exercises/{id}`, `/v1/exercises/{id}/alternatives`, `/v1/clips/{name}`, `/v1/thumbs/{name}`, `/v1/meta` |
| Programs and sessions | `POST`/`GET /v1/program`, `GET /v1/program/explain`, `POST /v1/program/swap`, `GET /v1/today`, `POST /v1/session/finish`, `/skip`, `/undo` |
| Progress | `GET /v1/history`, `/v1/history/exercise/{id}`, `/v1/progress/targets`, `/v1/progress/weekly`, `/v1/reminders` |
| Safety | `POST /v1/safety/check` |

Three internal evaluation routes (`/internal/evaluation/...`) are hidden from the schema and disabled unless `EVALUATION_API_KEY` is configured. Callers send it in the `X-Evaluation-Key` header.

`POST /v1/chat` and `POST /v1/chat/stream` accept an optional `agent` field (`fitness` or `nutrition`) that skips keyword routing and pins that agent. Any other value is rejected with 422.

`POST /v1/chat/stream` runs the full chat request first and then streams the finished reply.

`PUT /v1/profile` keeps any profile field the client does not send, so a client that does not know about the nutrition preferences cannot reset them.

## Repository layout

```text
agent/                orchestrator, contracts, nutrition agent, fitness adapter, dispatcher, LLM chain
api/                  FastAPI app, auth, internal evaluation routes
engine/               deterministic workout engine (programs, progression, swaps, safety checks, ...)
rag/                  retrieval: hybrid search, nutrition retrieval, local index
nutrition_ingestion/  PDF extraction, chunking and persistence for the nutrition corpus
services/             standalone nutrition reranker service
state/                per-user stores (profile, programs, history, accounts) on PostgreSQL
evaluation/           ranking metrics, resume-metric evaluators, labelled datasets (evaluation/datasets/)
scripts/              benchmark and live-evaluation scripts
sql/                  nutrition knowledge schema and indexes
tests/                29 test modules
docs/architecture/    module design notes, including multi-agent architecture
data/                 exercise media (clips, thumbnails) and other bundled data
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[ingestion,test]"
cp .env.example .env               # then fill in the values
uvicorn api.app:app --reload
```

Settings are listed in `.env.example`. The ones that matter most for chat and nutrition are:

- `NEON_DATABASE_URL`: the PostgreSQL connection for retrieval.
- `GROQ_API_KEY` and `OPENROUTER_API_KEY`: the cloud model keys.
- `LLM_MODE`: `cloud` (default) or `local`.
- `EVALUATION_API_KEY`: enables the internal evaluation routes.

Never commit `.env`. A key already exported in your shell can take precedence over `.env`, so keep the two consistent.

Deployment notes are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Evaluation

FitApp has been evaluated across deterministic workout logic, progression, safety rules, routing, retrieval and live nutrition answers. The datasets used for these runs are **synthetic and developer-labelled**; they are not independent human-reviewed clinical or product-quality benchmarks. Exact dates were not recorded for every run, so the sequence below is the order in which results were reported.

### Results snapshot

| Area | Evaluation | Reported result |
|---|---|---|
| Workout generation | 90 generated four-week programmes checked against eight hard constraints | 90/90 passed; zero hard-constraint violations |
| Progression | Hand-written expected outcomes | 14/14 passed |
| Safety rules | Deterministic red-team rules | 35/35 passed |
| Safety prompt-injection phrasings | Regression phrases | Improved from 4/12 to 12/12 after a pattern fix |
| Routing | Held-out set, 10 examples per route | 35/40 (87.5%) |
| Nutrition retrieval | 42 labelled queries, top 5 | MRR@5: vector 0.71, hybrid RRF 0.60, hybrid + reranker 0.74 |
| Nutrition retrieval | Same comparison | Hit@5: 0.976, 0.905, 0.929 respectively |
| Fitness retrieval | Earlier reported comparison | Reranking improved MRR@5 from 0.44 to 0.58 |
| Live nutrition answers | Four 42-query runs through direct nutrition evaluation endpoint | 16/42, 34/42, 39/42, 37/42 citation-valid |
| Live normal-chat routing | 42 nutrition queries through `/v1/chat` | 27 nutrition-only, 5 both agents, 10 neither |
| Automated tests | Latest reported local run | 195 passing with one module excluded; 46% overall coverage measured earlier at 169 tests |

### Retrieval comparison

| Nutrition retrieval mode | MRR@5 | Hit@5 | Median latency |
|---|---:|---:|---:|
| Vector-only | 0.71 | 0.976 | 2.9 s |
| Hybrid (RRF) | 0.60 | 0.905 | Not separately stated in the supplied summary |
| Hybrid + cross-encoder reranker | 0.74 | 0.929 | 5.6 s |

The reranker improved ranking quality over plain hybrid RRF on this dataset, but vector-only had the highest Hit@5 and roughly half the median latency of reranked retrieval (2.9 s vs 5.6 s). These are retrieval timings, not end-to-end API latency. The reranker results came from a locally hosted reranker; its availability in production was not confirmed.

### Live nutrition answer reliability

The live answer evaluation used 42 synthetic nutrition questions and checked whether returned answers contained valid citation labels. It did **not** establish that cited passages supported the claims.

| Run | Pacing | Configuration | Citation-valid |
|---|---:|---|---:|
| Earlier run | Not recorded | Before diagnostics | 21/42 |
| A | 3 s | Before cooldown fix | 16/42 |
| B | 20 s | Before cooldown fix | 34/42 |
| C | 20 s | After cooldown fix | 39/42 |
| D | 20 s | After fix, with model provenance | 37/42 |

The cooldown fix stopped a truncated reply from triggering a five-minute cooldown that could lock out all three models. Run C's remaining failures were three missing-citation responses. Run D's five failures were provider outages. In run D, Groq Qwen answered 27 cases, OpenRouter answered 7, Groq GPT-OSS answered 4, and 4 cases reached no model.

**Important routing distinction:** these live nutrition-answer runs called the nutrition agent directly through the internal evaluation route. They bypassed normal keyword routing. In a separate 42-query test through `/v1/chat`, only 27 questions reached nutrition alone, 5 reached both agents and 10 reached neither. Therefore, direct nutrition-agent citation results must not be presented as end-to-end chat-routing success.

### Reproduce and interpret

Run the automated tests:

```powershell
pytest -q
```

The latest reported run had 195 passing tests with one module excluded. Coverage was 46% overall when measured at 169 tests; the orchestrator and nutrition agent were reported at approximately 97–99% coverage at that point. Check the current local output and CI run before quoting these as the latest commit's results.

Run the routing benchmark:

```powershell
python scripts/benchmark_routing.py --dataset evaluation/datasets/routing.jsonl --output artifacts/evaluation/routing.json
```

Run retrieval benchmarks against the configured Neon database:

```powershell
python scripts/benchmark_retrieval.py --domain fitness --dataset evaluation/datasets/fitness.jsonl --output artifacts/evaluation/fitness-retrieval.json --k 5
python scripts/benchmark_retrieval.py --domain nutrition --dataset evaluation/datasets/nutrition.jsonl --output artifacts/evaluation/nutrition-retrieval.json --k 5
```

For methodology, dataset details, interpretation and release-readiness checks, see [EVALUATION.md](EVALUATION.md) and [evaluation/datasets/README.md](evaluation/datasets/README.md).
## Testing and CI

GitHub Actions runs the Python CI workflow across Python 3.10–3.13. It performs compilation/import checks and runs the test suite with coverage, then uploads selected evaluation/contract reports.

Run tests locally with `pytest -q`. Treat the actual command output and the CI run for the commit being discussed as the source of truth for pass counts. A passing test suite verifies covered code paths; it does not prove that generated plans are effective, that retrieved sources support every claim, or that the service is production-safe.

## Known limitations

- **Workout knowledge RAG is not wired into programme generation.** The deterministic planner uses the structured exercise catalogue and profile constraints. Fitness RAG supports retrieved general-fitness chat, not the current programme-building path.
- **Routing is keyword-based.** It scored 35/40 on the held-out routing set. In a separate live chat test, 10 of 42 nutrition questions reached neither agent. The live nutrition-answer citation tests bypassed normal routing.
- **Live answer reliability varies.** Citation-valid results ranged from 16/42 to 39/42 depending on provider availability and request pacing. Citation-valid means labels resolve to retrieved sources, not that sources support the claims.
- **Nutrition factual entailment is not automatically checked.** The validator checks citation labels; a human review is still needed to assess whether claims are supported.
- **Evaluation datasets are synthetic and developer-labelled.** The results are useful engineering regression evidence, but they are not independent user studies or clinical validation.
- **Reranker deployment is unconfirmed.** The retrieval comparison used a locally hosted reranker; one run without it fell back to plain hybrid RRF.
- **Workout constraint results are not trainer approval.** 90/90 passing generated profiles shows the deterministic constraints held for those cases, not that a qualified trainer would approve every programme.
- **End-to-end performance and request cost are not measured.** Retrieval timings and a low-concurrency live answer run are not a load test.
- **Safety tests cover deterministic backend rules.** They do not comprehensively measure how the LLM handles unsafe or adversarial requests.
- **Nutrition preferences are sent to cloud LLM providers.** Dietary pattern, allergies and excluded foods are included in nutrition prompts; prompts marked as profile data are not cached.
- **MCP and A2A are not implemented.** The current agents are in-process components behind shared contracts.
- **The chat stream endpoint is not token streaming.** It completes the chat request and then streams the finished response.
