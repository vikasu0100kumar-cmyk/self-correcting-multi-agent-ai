# Refine

Refine is a Python web application that generates, reviews, and revises answers through a self-correcting LangGraph workflow. It provides both a browser interface and HTTP APIs for DigitalOcean Serverless Inference.

The application uses:

- FastAPI and Uvicorn for the web server and APIs
- LangGraph for the Writer, Reviewer, and Reviser workflow
- LangChain OpenAI integration for DigitalOcean-compatible chat models
- Pydantic for request and reviewer-response validation
- Jinja2, JavaScript, and CSS for the browser interface
- Server-Sent Events (SSE) for live workflow progress

## How it works

```text
Browser or API client
        |
        v
FastAPI routes
        |
        v
LangGraph workflow
        |
        +--> Writer --> initial or revised draft
        |
        +--> Reviewer --> score and PASS/REVISE decision
        |
        +--> Reviser --> actionable revision instructions
                    |
                    +--> Writer (repeat until approved or limited)
```

| Agent | Responsibility |
|---|---|
| Writer | Creates the first answer and applies the Reviser instructions to later drafts |
| Reviewer | Scores the draft from 0 to 10 and returns structured PASS or REVISE JSON |
| Reviser | Turns reviewer feedback into a concise numbered revision plan |

The Reviewer considers factual accuracy, completeness, relevance, clarity, and examples. The Writer is rerun when the Reviewer chooses `REVISE`, the score is below `MIN_REVIEW_SCORE`, or the configured revision limit has not been reached.

## Project structure

```text
app.py                 FastAPI app, routes, health checks, and SSE streaming
backend.py             LangGraph workflow, agent prompts, models, and result assembly
main.py                Minimal placeholder entry point
test_inference.py      Reserved integration-test script (currently empty)
templates/index.html   Jinja2 browser interface
static/script.js       Fetch/SSE client and UI state management
static/style.css       Browser interface styles
pyproject.toml         uv project metadata and dependencies
requirements.txt       pip dependency list
uv.lock                uv lockfile
.env                   Optional local-only environment configuration
```

## Requirements

- Python 3.12 or later
- A DigitalOcean Model Access Key
- Network access to the configured DigitalOcean Serverless Inference endpoint
- `uv` recommended, or `pip` with a virtual environment

## Installation

### Using uv

```powershell
uv sync
```

### Using pip

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Create a local `.env` file in the project root:

```dotenv
MODEL_ACCESS_KEY=your-digitalocean-model-access-key
DO_INFERENCE_BASE_URL=https://inference.do-ai.run/v1

# Optional inference router
DO_INFERENCE_ROUTER=

# Direct model names used when no router is configured
DO_MODEL=kimi-k3
DO_WRITER_MODEL=kimi-k3
DO_REVIEWER_MODEL=kimi-k3
DO_REVISER_MODEL=kimi-k3

# Workflow limits
MAX_REVISIONS=3
MIN_REVIEW_SCORE=8
```

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `MODEL_ACCESS_KEY` | Yes | Empty | Authenticates requests to DigitalOcean Serverless Inference |
| `DO_INFERENCE_BASE_URL` | No | `https://inference.do-ai.run/v1` | OpenAI-compatible inference base URL |
| `DO_INFERENCE_ROUTER` | No | Empty | When set, every agent requests `router:<name>` |
| `DO_MODEL` | No | `kimi-k3` | Default direct model for all agents |
| `DO_WRITER_MODEL` | No | `DO_MODEL` | Direct model for the Writer |
| `DO_REVIEWER_MODEL` | No | `DO_MODEL` | Direct model for the Reviewer |
| `DO_REVISER_MODEL` | No | `DO_MODEL` | Direct model for the Reviser |
| `MAX_REVISIONS` | No | `3` | Maximum number of Reviser and Writer revision cycles |
| `MIN_REVIEW_SCORE` | No | `8` | Minimum score required for approval |

If `DO_INFERENCE_ROUTER` is set, it overrides `DO_WRITER_MODEL`, `DO_REVIEWER_MODEL`, and `DO_REVISER_MODEL`. The browser and runtime API report the configured requested model or router ID; they do not report provider fallback selections made by the inference service.

Models are initialized lazily. The web server can start without `MODEL_ACCESS_KEY`, but workflow requests fail until the key is configured.

Never commit `.env`, access keys, or other credentials.

## Run locally

Using uv:

```powershell
uv run python app.py
```

Using the virtual environment directly:

```powershell
python app.py
```

The application runs through `app.py` with Uvicorn on `127.0.0.1:8000` and reload enabled.

Open:

- Web interface: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

You can also run Uvicorn manually:

```powershell
uv run uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## HTTP API

### Health check

```http
GET /api/health
```

```json
{
  "status": "healthy"
}
```

### Runtime configuration

```http
GET /api/runtime
```

Returns the provider, endpoint, router state, configured agent request IDs, revision limit, and quality threshold.

### Complete a workflow

```http
POST /api/run
Content-Type: application/json

{
  "topic": "Explain retrieval-augmented generation."
}
```

The topic must be a non-empty string with no more than 10,000 characters.

Example with PowerShell:

```powershell
$body = @{ topic = "Explain retrieval-augmented generation." } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/run" -Method Post -ContentType "application/json" -Body $body
```

The response includes:

| Field | Description |
|---|---|
| `topic` | Trimmed workflow topic |
| `events` | Completed Writer, Reviewer, and Reviser node updates |
| `final_answer` | Latest Writer draft |
| `final_decision` | Final Reviewer decision |
| `final_score` | Final reviewer score from 0 to 10 |
| `final_feedback` | Final reviewer feedback, if the workflow ended unapproved |
| `approved` | Whether the final decision and minimum score are both satisfied |
| `revision_count` | Number of Reviser executions |
| `termination_reason` | `quality_threshold_reached`, `maximum_revisions_reached`, or `workflow_completed` |
| `total_agent_calls` | Number of completed agent nodes |
| `execution_time` | Workflow wall-clock time in seconds |

### Stream a workflow

```http
POST /api/stream
Content-Type: application/json
Accept: text/event-stream

{
  "topic": "Explain retrieval-augmented generation."
}
```

The browser uses `fetch` rather than `EventSource` because this endpoint accepts a JSON request body.

SSE event types:

| Event | Meaning |
|---|---|
| `start` | Streaming began and includes runtime metadata |
| `active` | An agent is currently running |
| `agent` | One agent node completed |
| `complete` | The workflow finished successfully |
| `failure` | A sanitized workflow or inference error occurred |

Example SSE frame:

```text
event: agent
data: {"step":1,"agent":"writer","draft":"...","revision_count":0}
```

The browser preserves completed agent events if a later inference or workflow call fails.

## Workflow behavior

1. The graph initializes the state and runs the Writer.
2. The Writer returns the first draft.
3. The Reviewer returns JSON containing `decision`, `score`, and `feedback`.
4. A low model-reported score is enforced to `REVISE` when it is below `MIN_REVIEW_SCORE`.
5. The Reviser creates a numbered correction plan when revisions remain.
6. The Writer applies that plan and returns a revised draft.
7. The graph stops after approval, after `MAX_REVISIONS` revisions, or on an error.

Example reviewer JSON:

```json
{
  "decision": "REVISE",
  "score": 6,
  "feedback": "Add a concrete example and clarify the retrieval step."
}
```

Reviewer JSON is recovered by finding a JSON object in otherwise extra text and is then validated with Pydantic.

## Error handling

Public API errors are intentionally sanitized:

| Failure | Public response |
|---|---|
| HTTP 401 | DigitalOcean authentication failed |
| HTTP 403 | Access denied; check the access key and router permissions |
| HTTP 429 | Inference rate limit reached |
| Timeout | Inference request timed out |
| Invalid state or reviewer JSON | Workflow validation failed |
| Other inference or workflow errors | Generic workflow failure |

Both `/api/run` and `/api/stream` log only exception types for failures. Raw exception messages and credentials are not returned to clients.

## Production deployment

Binding to `127.0.0.1:8000` is suitable only for local development. A deployment must:

- Bind Uvicorn or the platform process to the required host and port
- Store `MODEL_ACCESS_KEY` in platform secret management
- Add authentication and authorization if the API is public
- Add request size, concurrency, and per-client rate limits
- Configure request and upstream timeout policies
- Use structured application and provider logging
- Monitor health, latency, inference failures, revision counts, and token usage
- Set model and workflow variables explicitly for each environment
- Exclude `.env` and virtual environments from source-control and deployment archives

The streaming endpoint sets `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`. Reverse proxies should also:

- Disable proxy buffering
- Support long-lived and chunked responses
- Preserve `text/event-stream`
- Allow sufficient read and write timeout values

This repository does not currently include an automated test suite or deployment manifest. Do not treat `test_inference.py` as a complete integration test; it is currently a placeholder.
