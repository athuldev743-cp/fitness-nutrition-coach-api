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

The repository includes evaluation tooling and datasets for routing, fitness and nutrition retrieval, workout constraints, progression and safety. These datasets and scripts are evaluation infrastructure; their existence does not by itself establish that the labels have been independently reviewed or that the reported results represent production quality.

**Current reporting rule:** do not publish an accuracy, retrieval-quality, citation-grounding, safety or end-to-end latency score until the dataset labels, corpus snapshot, model/reranker configuration and generated report have been reviewed and retained together. The evaluation guide currently marks the headline quality metrics as not yet defensible.

| Area | Available evaluation | Current reporting status |
|---|---|---|
| Agent routing | Labelled JSONL benchmark; accuracy, confusion matrix, per-route precision/recall/F1 | No independently verified score published |
| Fitness retrieval | Vector-only vs hybrid RRF vs cross-encoder reranking; Precision@K, Recall@K, MRR@K, NDCG@K and retrieval latency | No independently verified score published |
| Nutrition retrieval | Same retrieval comparison, including reranker fallback status | No independently verified score published |
| Workout generation | Profile-based constraint audit for equipment, difficulty, limitations, references, session count, four-week structure and prescriptions | Test/benchmark tooling exists; no aggregate quality claim published |
| Progression | Deterministic progression cases | Unit/evaluation cases exist; no broad real-user quality claim |
| Nutrition grounding | Citation-label validation and a manual claim-support audit protocol | Citation labels are checked; factual entailment is not automatically proven |
| Safety | Deterministic safety rules and red-team cases | Passing rule tests do not establish medical safety |
| API performance and cost | Retrieval timing and scripts for live evaluation | End-to-end API latency and request cost are not established by retrieval benchmarks |

### Reproduce evaluations

Run the test suite:

```powershell
pytest -q
```

Run the routing benchmark:

```powershell
python scripts/benchmark_routing.py --dataset evaluation/datasets/routing.jsonl --output artifacts/evaluation/routing.json
```

Run retrieval benchmarks against the configured Neon database:

```powershell
python scripts/benchmark_retrieval.py --domain fitness --dataset evaluation/datasets/fitness.jsonl --output artifacts/evaluation/fitness-retrieval.json --k 5
python scripts/benchmark_retrieval.py --domain nutrition --dataset evaluation/datasets/nutrition.jsonl --output artifacts/evaluation/nutrition-retrieval.json --k 5
```

For the full methodology, dataset requirements, interpretation rules and release-readiness checklist, see [EVALUATION.md](EVALUATION.md) and [evaluation/datasets/README.md](evaluation/datasets/README.md).

## Testing and CI

GitHub Actions runs the Python CI workflow across Python 3.10–3.13. It performs compilation/import checks and runs the test suite with coverage, then uploads selected evaluation/contract reports.

Run tests locally with `pytest -q`. Treat the actual command output and the CI run for the commit being discussed as the source of truth for pass counts. A passing test suite verifies covered code paths; it does not prove that generated plans are effective, that retrieved sources support every claim, or that the service is production-safe.

## Known limitations

- **Citation validity is not factual support.** The automated check confirms labels, not that the cited text supports each claim. Factual support still needs human review.
- **Live results vary between runs** (16/42 to 39/42 so far), mainly with free-tier provider availability and pacing. Why qwen answered only 27 of 42 cases in the last run has not been root-caused.
- **The reranker in production is unconfirmed.** The retrieval numbers above come from a local reranker. A separate run with no reranking available fell back to RRF for all 42 queries.
- **Routing is keyword-based.** It missed 5 of 40 held-out queries. Mixed queries run the two agents in sequence, not in parallel.
- **Fitness RAG is not part of programme construction.** It supports the retrieved general-fitness chat path, while the workout planner currently builds programmes from the structured exercise catalogue and deterministic constraints. If research-backed programme selection is a product requirement, integrate and evaluate that path separately.
- **Nutrition questions without a known keyword are not routed to the nutrition agent.** Of the 42 nutrition evaluation queries, `/v1/chat` routes 27 to the nutrition agent only, 5 to both agents and 10 to neither (for example "potassium intake recommendations" or "iron requirement for women" get a clarification prompt). The live nutrition evaluation bypasses this step. Clients can avoid the gap with the optional `agent` field on `/v1/chat`.
- **Mixed-agent status:** when one agent returns `refused` or `error` and the other `ok`, the combined status becomes `needs_clarification`.
- **Coverage is uneven:** several engine modules had no test coverage in the measured run.
- **Saved nutrition preferences are sent to the cloud LLM providers.** Dietary pattern, excluded foods, allergies and the other saved nutrition fields are part of the nutrition prompt and are not redacted. Such prompts carry the `FACTS:` marker, so they are never cached and, in hybrid mode, stay on the local model.
- **MCP and A2A are design notes, not features.**
