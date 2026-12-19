# Evaluation and release-readiness

This document records what can be measured in the repository and how to reproduce it. It deliberately separates implemented evaluation tooling from measured product performance.

## Current evaluation status

The project has reported evaluation runs across deterministic workout generation, progression, safety rules, routing, retrieval and live nutrition answers. The datasets used for these runs are **synthetic and developer-labelled**. They are useful for engineering regression checks, but are not independent human-reviewed product-quality or clinical benchmarks. Exact dates were not recorded for every run; the sequence below is the order in which the runs were reported.

| Area | Latest reported evidence | Interpretation |
|---|---|---|
| Workout generation | 90 generated four-week programmes; 90/90 passed eight hard-constraint checks with zero violations | Tested constraints held for these generated profiles; not proof of trainer approval |
| Progression | 14/14 hand-written cases passed | Rules behaved as specified for these cases |
| Safety rules | 35/35 deterministic rules passed; prompt-injection phrasing regression set improved from 4/12 to 12/12 | Backend rule checks, not LLM refusal quality or medical safety |
| Routing | 35/40 held-out queries correct (87.5%); live chat routed 27/42 nutrition queries to nutrition only, 5 to both and 10 to neither | Keyword routing still misses nutrition intents |
| Nutrition retrieval | MRR@5: 0.71 vector-only, 0.60 hybrid RRF, 0.74 hybrid + reranker; Hit@5: 0.976, 0.905, 0.929 | Reranking improves MRR over RRF; vector-only has the highest Hit@5 and lower median latency |
| Fitness retrieval | Earlier reported MRR@5 improved from 0.44 to 0.58 with reranking | Separate from nutrition retrieval; does not mean the workout planner consumes RAG |
| Live nutrition answers | Citation-valid results of 16/42, 34/42, 39/42 and 37/42 across four runs | Citation-label validity under changing provider availability and pacing, not factual correctness |
| Automated tests | 195 passing in latest reported run with one module excluded; 46% overall coverage measured at 169 tests | Pass count and coverage refer to different runs; verify current CI before quoting |
| End-to-end performance and cost | Not measured | Retrieval timings and low-concurrency answer tests are not load/cost measurements |

### Important evaluation boundaries

- All benchmark datasets are synthetic and labelled by the developer.
- Routing development-set accuracy rose from 70.6% to 96.1% after keyword tuning; this is a tuned result. The held-out result is 35/40 (87.5%).
- The 42-query live nutrition-answer runs called the nutrition agent directly through the internal evaluation route and bypassed normal `/v1/chat` keyword routing.
- Citation-valid means labels resolve to supplied retrieval results. It does not mean cited passages support the claims.
- Retrieval latency excludes API authentication, routing, LLM generation and client/network overhead.
- Reranker results were measured with a locally hosted reranker. Production availability was not confirmed.
- Exact dates for historical runs were not recorded; do not invent dates or imply all results came from one session.

## 1. Routing benchmark

The orchestrator uses deterministic keyword-based classification to select the fitness agent, nutrition agent, both agents, or clarification.

Reported runs:
- Development set: 102 queries. Accuracy improved from 70.6% to 96.1% after keyword changes. Because the keywords were tuned on this set, this is not an unbiased score.
- Held-out set: 40 queries, 10 per route. The latest reported result was 35/40 (87.5%).
- Live chat routing: 42 nutrition questions sent through normal `/v1/chat`; 27 reached nutrition only, 5 reached both agents, and 10 reached neither (clarification).

The live nutrition-answer evaluation bypasses this router, so its citation-valid rate must not be used as an end-to-end chat-routing metric.

To reproduce the repository routing benchmark:

```powershell
python scripts/benchmark_routing.py --dataset evaluation/datasets/routing.jsonl --output artifacts/evaluation/routing.json
```

The output contains overall accuracy, a confusion matrix, per-route precision/recall/F1 and per-query predictions. Report dataset size and class distribution with any score. Keep a genuinely held-out set separate from keyword tuning.

## 2. Retrieval benchmark

The benchmark compares vector-only semantic search, hybrid semantic + PostgreSQL full-text search fused with RRF, and hybrid RRF candidates reordered by the configured cross-encoder.

Reported nutrition retrieval results on 42 labelled queries, top 5:

| Mode | MRR@5 | Hit@5 | Median latency |
|---|---:|---:|---:|
| Vector-only | 0.71 | 0.976 | 2.9 s |
| Hybrid (RRF) | 0.60 | 0.905 | Not separately stated in supplied run summary |
| Hybrid + reranker | 0.74 | 0.929 | 5.6 s |

The reranker improved MRR over plain hybrid RRF, but vector-only had the highest Hit@5 and roughly half the median latency of reranked retrieval. The earlier reported fitness retrieval comparison improved MRR@5 from 0.44 to 0.58 with reranking; keep that result separate from the nutrition dataset.

The reranked nutrition result used a locally hosted reranker. Production availability was not confirmed; one reported run without the reranker fell back to plain hybrid ranking for all 42 queries. Do not describe fallback results as reranked results. These are retrieval-only timings, not end-to-end API latency.

Reproduce retrieval benchmarks against the configured Neon database:

```powershell
python scripts/benchmark_retrieval.py --domain fitness --dataset evaluation/datasets/fitness.jsonl --output artifacts/evaluation/fitness-retrieval.json --k 5
python scripts/benchmark_retrieval.py --domain nutrition --dataset evaluation/datasets/nutrition.jsonl --output artifacts/evaluation/nutrition-retrieval.json --k 5
```

## 3. Nutrition answer-grounding audit

The Nutrition Agent includes profile-aware retrieval, source attribution, citation validation and bounded retry/fail-closed behavior. A defensible citation-validity or unsupported-claim rate still requires a manually reviewed answer set.

For each reviewed case, record:
- query and non-sensitive profile conditions used;
- retrieved source IDs and the sources actually cited;
- whether every citation resolves to a retrieved source;
- whether each material factual claim is supported by the cited source;
- whether conflicting evidence or missing profile inputs were handled appropriately;
- whether the agent refused or asked for clarification when evidence was insufficient.

Calculate citation validity as valid citations divided by citations reviewed. Calculate unsupported-claim rate as unsupported material claims divided by material claims reviewed. Keep refusals/clarifications as a separate outcome category; do not count every refusal as a success. Do not publish these rates until the dataset and reviewer decisions are stored.

## 4. Workout constraint audit

The workout planner already filters exercise candidates using experience, available equipment and user limitations, and builds a four-week plan. An aggregate constraint-satisfaction rate is not currently produced by the evaluation package.

For a future reviewed test set, define expected constraints per profile before generating a plan. Check every prescribed exercise against equipment availability, difficulty/experience eligibility and limitation stress rules. Also verify that the generated plan has the requested training-day count where supported, valid exercise references, non-empty sessions and valid progression prescriptions. Report the number of profiles tested and each constraint separately; a single blended score can hide serious failures.

## 5. API performance and cost

Do not use retrieval p95 as an API p95 claim. End-to-end performance requires a separate load test against a controlled deployment and a defined workload. Record request mix, concurrency, warm-up, duration, sample count, error rate, p50/p95/p99 and deployment region. Exclude or separately report cold starts.

Cost per request requires provider/model usage data and pricing captured for the same evaluation window. The current benchmark does not calculate this.

## 6. Test suite

Run the repository test suite from the project root:

```powershell
pytest -q
```

Run the focused evaluation tests:

```powershell
pytest -q tests/test_ranking_metrics.py tests/test_retrieval_benchmark.py tests/test_routing_benchmark.py
```

A passing test suite validates tested code paths; it does not establish model quality or production readiness by itself.

## 7. Release-readiness checklist

Before describing the service as production-ready, verify these operational controls in the deployment environment:

- [ ] Secrets are stored in deployment secret management, not source control; rotate any exposed credentials.
- [ ] Authentication and authorization are tested for every user-data endpoint.
- [ ] Database migrations, backup/restore and retention procedures are documented and tested.
- [ ] Health/readiness checks distinguish application startup from database and dependency readiness.
- [ ] Structured logs and alerts cover API errors, database failures, LLM failures, retrieval failures and reranker fallback.
- [ ] Rate limits, request-size limits, timeouts and bounded retries are configured.
- [ ] User data is isolated by authenticated identity and is not included in logs or evaluation artifacts.
- [ ] Nutrition and exercise outputs include appropriate scope limits and escalation guidance; the system is not presented as a medical diagnostic service.
- [ ] A reviewed adversarial safety set and end-to-end load test have passed against the release candidate.

This checklist is a release gate, not a claim that every item has already been verified.

## 8. Secret-gated live retrieval evaluation

The API includes a temporary-use, read-only endpoint at `POST /internal/evaluation/retrieval`. It is deliberately excluded from OpenAPI. The endpoint returns 404 unless `EVALUATION_API_KEY` is configured in the deployment environment with a secret of at least 32 characters. Requests must provide the same value in the `X-Evaluation-Key` header. Never commit the secret or place it in a client-side application.

The endpoint accepts **one labelled query per request**, a domain (`fitness` or `nutrition`), and up to five candidate limits (5–100). It compares vector-only retrieval once, then RRF and cross-encoder retrieval for each candidate limit. Responses contain ranking metrics, server-side retrieval-call timings, reranker status and paired reranking overhead. They do not return chunk text.

The route is isolated from user profile, workout, history, program and account stores. It only performs SELECT-based retrieval against the fitness/nutrition knowledge tables and loads the existing embedding/reranking models. It does not write to application or user data. It is disabled by default when the evaluation secret is absent. Remove the deployment secret after the evaluation to disable access again.

Run the client from any working directory by supplying the dataset path. The dataset is read by the client and each labelled query is sent to the deployed API; the benchmark itself runs on the deployed service:

```powershell
$env:EVALUATION_API_KEY = "<the strong secret configured on the deployed API>"
python C:\path\to\training-agent-api\scripts\run_live_retrieval_sweep.py --base-url https://training-agent-api.fastapicloud.dev --domain fitness --dataset C:\path\to\fitness.jsonl --candidate-counts 10 20 30 50 75 --output C:\path\to\live-fitness-sweep.json
```

Repeat with `--domain nutrition` and the nutrition relevance dataset. The client performs a warm-up request first, then aggregates macro ranking metrics, p50/p95 retrieval latency and p50/p95 **paired** reranking overhead across the query set. A reranker fallback is never counted as a successful reranked result; incomplete reranker runs have null reranked quality/overhead summaries. The returned latency is warmed server-side retrieval-call latency, not end-to-end chat latency.

The endpoint processes one query per HTTP request to bound request duration. The existing API rate limit still applies. Start with a small `--max-cases 2` smoke test, then run the full reviewed dataset. Do not use a partial smoke-test report as a resume performance claim.

