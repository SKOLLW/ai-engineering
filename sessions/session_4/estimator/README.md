# Estimator - Session 4 pre-exercise

This is the Session 3 estimator, upgraded for the Session 4 pre-exercise.
The chat UI became a typed form. The prompt moved from an f-string in code
to versioned Jinja2 templates. The form sends JSON to `POST /api/v1/estimate`.
The service renders the prompt, calls the model, and returns the estimate text.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.11, Docker Desktop (for Redis only).

1. Copy the example settings file and set your key.

   Windows PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```

   macOS / Linux:

   ```bash
   cp .env.example .env
   ```

   Open `.env` and set `OPENAI_API_KEY`. `ANTHROPIC_API_KEY` is optional: it is the backup
   model if OpenAI fails. Never commit `.env`.

   If you run uvicorn on your machine (not in Docker), set `REDIS_URL=redis://localhost:6379`
   in `.env`. The example file uses `redis://redis:6379`, which only works inside Docker.

2. Install the dependencies:

   ```
   uv sync
   ```

3. Start Redis (the cache):

   ```
   docker compose up -d redis
   ```

   The app also works without Redis. Cache errors are logged and skipped, but nothing is cached.

4. Terminal 1, the API:

   ```
   uv run uvicorn app.main:app --reload
   ```

5. Terminal 2, the form:

   ```
   uv run streamlit run streamlit_app.py
   ```

   Open http://localhost:8501.

API docs: http://localhost:8000/docs

Example request (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/estimate `
  -ContentType "application/json" `
  -Body '{"description":"A mobile app for a gym to book classes and pay online.","project_type":"mobile_app","detail_level":"summary","output_format":"phases_table"}'
```

Same request (macOS / Linux):

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{"description":"A mobile app for a gym to book classes and pay online.","project_type":"mobile_app","detail_level":"summary","output_format":"phases_table"}'
```

Allowed values:
- `project_type`: `mobile_app`, `web_saas`, `internal_tool`, `data_pipeline`
- `detail_level`: `summary`, `medium`, `detailed`
- `output_format`: `phases_table`, `line_items`, `narrative`
- `description`: 20 to 2000 characters

## Tests

```
uv run pytest -q                  # all tests, no network, no real LLM calls
uv run pytest tests/prompts -v    # template tests only
uv run ruff check .               # lint
```

## How it works

```
Streamlit form
  -> POST /api/v1/estimate            (app/routers/estimations.py)
  -> exact-match cache lookup (Redis) key = 4 form fields + prompt version + model
       hit  -> return the stored text, cost 0
       miss -> render_estimation_prompt()   (app/prompts/loader.py)
            -> LLM wrapper (LiteLLM)        system message + user message
            -> model answers
            -> store in cache (only if it finished normally), return the response
```

The response is `EstimationResponse(text, prompt_version, metrics)`.
`metrics` is optional (see extras).

Prompt layout:

```
app/prompts/
  loader.py
  estimation/
    v1/
      system.j2     role, rules, format and detail switches
      user.j2       the description, inside <project_description> tags
      examples.j2   reference examples
```

The loader builds the template path from the version string
(`estimation/<version>/system.j2`). To add a v2:

1. Copy `app/prompts/estimation/v1/` to `app/prompts/estimation/v2/` and edit the files.
   In the new `system.j2`, change the line that includes `estimation/v1/examples.j2` to `v2`.
   Otherwise v2 still loads the v1 examples.
2. Call `render_estimation_prompt(request, version="v2")`.

The loader needs no change. Note: the endpoint currently sets `PROMPT_VERSION = "v1"` in
`app/routers/estimations.py`. Change that one constant to serve v2. The version is part of the
cache key and of the response, so old and new answers do not mix.

The loader uses Jinja2 `StrictUndefined`: a misspelled variable raises an error
instead of rendering an empty string.

## What a template test covers

The tests in `tests/prompts/test_estimation_v1.py` (43 cases, about 0.1 s, no network) check
the prompt we build:

- the user text sits inside `<project_description>` and never leaks into the system message;
- each output format and detail level switches the right instructions on or off;
- all 36 combinations of the three form fields render two non-empty prompts;
- a misspelled variable and an unknown version raise errors.

They do not check whether the model obeys the prompt. That needs real calls and a
separate evaluation.

## Extras beyond the exercise

These are additions. The exercise did not ask for them.

- **Metrics.** The response has an optional `metrics` field: model, provider, input/output
  tokens, cost in USD, latency in ms, finish reason, cache hit. Streamlit shows it in a sidebar
  "Last call", with plain-English stop reasons.
- **Cut-off answers are not cached.** If `finish_reason` is not `"stop"` (for example the answer
  hit the token limit), the endpoint and the wrapper do not cache it. The user still gets the text.
- **Wrapper bug 1: random provider.** Both LiteLLM Router deployments shared the name
  `"estimator"`, so the Router picked OpenAI or Anthropic at random. They are now `"primary"` and
  `"fallback"`, and the fallback runs only when the primary fails.
- **Wrapper bug 2: cost shown as $0.** Dated model names such as `gpt-4o-mini-2024-07-18` were
  missing from the price table. The wrapper now matches the longest known prefix and logs a
  `model_price_unknown` warning for unknown models.
- **No streaming, by design.** The answer is a single JSON response. The old chat, stream and
  evaluation code, and their tests, were deleted.

## Out of scope (left for the live session)

- Structured JSON output
- Output guardrails
- Semantic cache

## Bonus: prompt versioning (v2)

`app/prompts/estimation/v2/` is a second prompt version. It has ONE change from v1: a different
set of 3 example projects in `examples.j2` (a booking website, an HR portal, an IoT dashboard).
`system.j2` and `user.j2` are the same as v1, except that v2 includes its own examples file.

Pick the version with the optional query parameter `prompt_version` (`v1` or `v2`, default `v1`).
Any other value returns 422.

```bash
curl -X POST "http://localhost:8000/api/v1/estimate?prompt_version=v2"   -H "Content-Type: application/json"   -d '{"description": "A mobile app to book padel courts with online payments.", "project_type": "mobile_app", "detail_level": "medium", "output_format": "phases_table"}'
```

The cache key includes the prompt version, so a v1 answer is never served for v2. The Streamlit
form has a "Prompt version" selectbox that sends this parameter.

## Bonus: similar past projects

`EstimationRequest` has an optional field `reference_projects`: a list of up to 5 real past
projects (`name`, `project_type`, `actual_hours`, and optional `actual_cost_eur` and
`duration_weeks`). An empty list is stored as `None`. When the list is present, both `v1` and `v2`
`user.j2` render a `<reference_projects>` block with a `{% for %}` loop and ask the model to use
those figures as a reference. Without the field, the prompt is unchanged.

The list is part of the cache key. A request with references never gets the cached answer of the
same request without them. Keys for requests without references are the same as before.

The Streamlit form has an expander "Similar past projects (optional)" with an editable table.
A later session (RAG) could fill this list automatically from a project database.

## Bonus: prompt log

Each render of a prompt logs one structlog event, `prompt_rendered`. It helps with debugging in
production. The event holds no prompt text, no description and no project names (they can contain
personal data). It holds only the version, short hashes (first 12 hex chars of SHA-256) and sizes.

```text
event=prompt_rendered prompt_version=v1 system_hash=3f9a1c07b2de user_hash=a81c44e90b17 system_chars=2874 user_chars=412 reference_projects_count=0
```

- `user_hash` changes with every different request. This is normal.
- `system_hash` must stay the same for the same version and the same options (`output_format`).
  If it changes, someone edited the template in place. Make a new version folder instead.
- The same two hashes in two logs mean the model got the exact same prompt.
