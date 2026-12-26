# Estimator: AI service for software estimation

FastAPI service that estimates software projects with an LLM. It is a CAG design: the context goes into the prompt. It has no retrieval.

The starting code is `upstream/session_05_live`. It gives typed and structured output, guardrails, caches on the one-shot path, and conversational sessions with memory and attachments.

## What Session 6 adds

A stress test of the conversational path:

- Each successful turn is recorded (`turn_observed`): sizes, tokens, cost, latency and tier.
- `GET /sessions/{id}` also returns that record, the stored summary and the anchors.
- A runner plays scripted conversations, with and without PDF attachments, and writes one CSV row per turn.
- Metrics for the latency limit, the cost limit and memory drift.
- A report: **[evals/stress/REPORT.md](evals/stress/REPORT.md)**. The results are there.

## Setup

Run all commands from this folder. You need Python 3.11 or newer and `uv`.

```bash
uv sync
cp .env.example .env   # then add your API key
```

The stress test uses `gpt-4o-mini`, so set `OPENAI_API_KEY`.

Redis is not needed for the conversational path, which has no cache. When Redis cannot be reached, the semantic cache switches itself off.

## Run the app

```bash
uv run uvicorn app.main:app --reload
```

The service is at `http://localhost:8000` (Swagger at `/docs`, health at `/health`).

With Docker, which also starts Redis Stack:

```bash
docker compose up --build
```

The Streamlit form calls the one-shot endpoint `POST /api/v1/estimate`:

```bash
uv run streamlit run streamlit_app.py
```

### Endpoints

| Endpoint | What it does |
|---|---|
| `POST /api/v1/estimate` | One-shot estimate. Uses the exact and semantic caches. |
| `POST /sessions` | Creates a conversational session. |
| `POST /sessions/{id}/estimate` | One turn (multipart: `transcript`, `project_type`, `detail_level`, `output_format`, `attachments`). |
| `POST /sessions/{id}/estimate-acb` | One turn with the Actor-Critic-Boss loop. Not part of the stress test. |
| `GET /sessions/{id}` | Session state: metadata, summary, anchors, last turn record. |

Sessions live in memory. A restart removes them.

## Run the stress test

**It calls a paid model.** It runs inside the process by default. To use a running server, add `--http http://localhost:8000`.

**Always set `--output`.** The default is `evals/stress/results.csv`, which holds the measured results, and a run overwrites it.

A small example (6 turns):

```bash
uv run python -m evals.stress.run --scenarios pivot --attachment-sizes 0 --repeats 1 --turns 6 --output evals/stress/example.csv
```

The reduced matrix of the report (96 turns):

```bash
uv run python -m evals.stress.run --attachment-sizes 0 --repeats 1 --turns 20 --output evals/stress/reduced.csv
uv run python -m evals.stress.run --attachment-sizes 5,20,50,100 --repeats 3 --turns 1 --output evals/stress/reduced.csv --append
```

These two commands give the same matrix in one file. The measured CSV was made in several runs and then joined.

The full matrix of the statement (900 turns, much more cost):

```bash
uv run python -m evals.stress.run --output evals/stress/full.csv
```

Other options: `--scenarios` (`growing`, `pivot`, `contradiction`), `--latency-budget-ms` (default 4000), `--cost-budget-usd` (default 0.002).

## Regenerate the report tables

No model call.

```bash
uv run python -m evals.stress.summarize
uv run python -m evals.stress.summarize --input evals/stress/reduced.csv
```

The first command reads the measured results. The second reads your own run.

## Tests and lint

```bash
uv run pytest
uv run ruff check .
```

## How it works

One turn of the stress test:

1. **Runner** (`evals/stress/run.py`) sends the turn to the session endpoint.
2. **Router** (`app/routers/sessions.py`) extracts the attachment text, cuts it at `MAX_ATTACHMENT_CHARS` (60,000) and adds it to the transcript.
3. **Service** (`app/services/estimation.py`) runs the input guardrail, picks the tier and builds the prompt with the project metadata and history.
4. **Wrapper** (`app/services/llm_wrapper.py`) calls the model and returns tokens, cost and latency.
5. **Memory:** the service adds the turn to the history. The window keeps 6 turns. Older turns go to anchors or to a summary. A second call updates the project metadata.
6. **`turn_observed`:** the service logs the turn record and keeps it on the session.
7. **Snapshot:** the runner reads `GET /sessions/{id}`.
8. **Metrics** (`evals/stress/metrics.py`) check the limits and search the stored memory for each fact.
9. **CSV row:** the runner writes one row. It also writes the answer summary and the snapshot to a `.raw.jsonl` file.

## Files new or changed in Session 6

| File | Job |
|---|---|
| `app/services/llm_wrapper.py` | Adds `tokens_in`, `tokens_out` and `cost_usd` to structured calls. |
| `app/services/estimation.py` | Builds and logs `turn_observed`. |
| `app/sessions/models.py` | Keeps the turn count and the last record. |
| `app/routers/sessions.py` | Returns the record, summary and anchors in `GET`. |
| `app/schemas/estimation.py` | Computes the total in code on the conversational path. |
| `evals/stress/scenarios.py` | Three 20-turn conversations and their facts. |
| `evals/stress/fixtures/build_pdfs.py` | Builds the PDFs of 5, 20, 50 and 100 KB of text. |
| `evals/stress/run.py` | Runner. |
| `evals/stress/metrics.py` | Latency, cost and memory drift metrics. |
| `evals/stress/summarize.py` | Report tables from the CSV. |
| `evals/stress/results.csv` | Measured results, one row per turn. |
| `evals/stress/REPORT.md` | Report. |
| `tests/test_stress_*.py`, `tests/test_turn_observed.py`, `tests/test_conversational_total.py` | Tests for the above. |
| `pyproject.toml`, `uv.lock` | Add `fpdf2` (development) to build the PDFs. |

## Design decisions

- **Turn record through `GET /sessions/{id}`.** The runner does not parse logs. A response is simpler and safer to read.
- **Separate metrics module.** `evals/metrics.py` judges an `EstimationResult`. The stress metrics read a turn record or a session snapshot.

## Extras beyond the statement

- The total cost of an estimate is computed in code on the conversational path. The report explains why.
- `summarize.py`.
- CSV columns `drift_*` (one per key fact) and `attachment_recall`.
- Options `--turns`, `--append`, `--latency-budget-ms` and `--cost-budget-usd`.
- The raw turn data is kept locally (`*.raw.jsonl`, not in Git).

## Out of scope

- RAG.
- Tuning the CAG design.
- Comparing providers or models.
- Bursts of requests.
