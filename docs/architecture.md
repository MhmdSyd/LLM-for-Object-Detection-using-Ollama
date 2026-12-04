# Architecture

This document explains how Stamp & Object Detector is built: the components, how a request flows through them, the data model, and how to extend it. For installation and usage see the [README](../README.md).

## Design principles

- **One process, no infrastructure.** FastAPI serves the API and the UI; a background thread does the work; SQLite stores everything. There is no queue, broker, container or build step.
- **Local first.** The model runs in Ollama on the user's machine. Documents never leave it.
- **Modes are prompts.** The two detection options (stamp, general object) use one code path and one model. They differ only by prompt, JSON schema and the label on each box, so adding or tuning an option is a prompt change, not new machinery.
- **Show the real output.** Boxes are displayed exactly as the model returns them. Nothing is measured, trimmed or merged afterwards, so a comparison between models or prompts is a comparison of the models and prompts.
- **Everything is reproducible.** A run stores the prompts and settings it was started with, and every model call is logged with its complete prompt and answer.
- **Fail soft, say why.** Broken model answers are retried or partially recovered, and every failure is written next to the page it belongs to.

## Components

```mermaid
flowchart TB
    subgraph Browser
        UI["Single-page UI<br/>static/index.html, style.css, app.js"]
    end

    subgraph Process["Python process (uvicorn)"]
        MAIN["main.py<br/>app, static files, page images"]
        ROUTES["routes.py<br/>REST API"]
        PIPE["pipeline.py<br/>worker thread per run"]
        DET["detector.py<br/>3 attempts per page, recovery"]
        OC["ollama_client.py<br/>streaming calls, logging"]
        SCH["schemas.py<br/>schema, prompt rendering, parsing"]
        PROMPTS["prompts.py<br/>built-in prompts of both options"]
        DBM["db.py<br/>SQLite and migrations"]
        STATE["state.py<br/>cancel flag"]
    end

    subgraph External["On this machine"]
        OLLAMA["Ollama<br/>vision model"]
        DISK[("data/<br/>history.db, uploads, images")]
    end

    UI <-->|"HTTP / JSON"| MAIN
    MAIN --> ROUTES
    ROUTES -->|"BackgroundTasks"| PIPE
    ROUTES --> DBM
    ROUTES --> PROMPTS
    PIPE --> DET
    DET --> OC
    DET --> SCH
    OC -->|"HTTP, streaming"| OLLAMA
    PIPE --> DBM
    OC --> DBM
    DBM --> DISK
    PIPE --> DISK
    PIPE --> STATE
    ROUTES --> STATE
    OC --> STATE
```

| Module | Responsibility |
|---|---|
| `app/main.py` | Creates the FastAPI app, mounts `/static` (UI) and `/images` (rendered pages), serves `/` |
| `app/routes.py` | The REST API. Validates uploads and settings, stores the files, queues the worker |
| `app/pipeline.py` | `process_run`: renders PDFs and images to `page_<n>.png`, calls the detector for each page, saves results, handles stop and errors |
| `app/detector.py` | `run_page`: builds the prompt and schema for the run's mode, makes up to three attempts, recovers partial answers |
| `app/ollama_client.py` | `call_ollama`: streams from `/api/chat`, enforces timeout and token cap, detects repetition loops, honours Stop, and writes every call to `ai_calls` |
| `app/schemas.py` | The JSON schema sent to the model, prompt placeholders and the output-format footer, normalising an answer into the stored result, recovering complete boxes from a cut-off answer |
| `app/prompts.py` | `MODES`: label, system prompt and user prompt of each option. Served by `/api/defaults` |
| `app/db.py` | Connection helper, table creation, migrations for databases made by older versions |
| `app/config.py` | Paths, limits (`MAX_DETECTIONS`), starting settings (`DEFAULT_PARAMS`) and environment variables |
| `app/state.py` | `CANCELLED` set and the `Cancelled` exception, shared between request threads and the worker |

Dependencies point one way: `routes -> pipeline -> detector -> ollama_client -> db/config/state`. Only `main.py` and `routes.py` import FastAPI.

## Request lifecycle

```mermaid
sequenceDiagram
    participant B as Browser
    participant R as routes.py
    participant W as pipeline.py (worker thread)
    participant D as detector.py
    participant M as Ollama
    participant S as SQLite and data/

    B->>R: POST /api/runs (files, mode, query, prompts, settings)
    R->>R: validate files and settings
    R->>S: insert run, save uploads
    R-->>B: run_id
    R->>W: BackgroundTasks.add_task(process_run)
    W->>S: count pages, then render PDFs and images to PNG
    loop each page
        W->>D: run_page(run_id, page, run, image_path)
        loop up to 3 attempts
            D->>M: system prompt, user prompt, page image, JSON schema
            M-->>D: streamed answer
            D->>S: log the call (prompts and full answer)
        end
        D-->>W: result, raw answer, error
        W->>S: save result and timing
    end
    W->>S: run status = done
    loop every 1.5 s while running
        B->>R: GET /api/runs/{id}
        R->>S: read run, pages, results
        R-->>B: JSON
    end
```

1. **Upload.** `create_run` checks the extensions (PDF, JPG, PNG) and the mode *before* creating anything, so a bad request rejects the whole upload. General mode also requires a non-empty `query`. It stores the settings and the prompts actually used (an empty prompt is replaced by the mode's built-in one) in the `runs` row, and the files in `data/uploads/<run>/`.
2. **Render.** `pipeline.render_sources` turns each PDF page (at the chosen DPI) and each image into a PNG. Images get EXIF rotation applied, transparency flattened onto white, and are scaled down if larger than 4096 px. One `pages` row is created per page with its source name.
3. **Detect.** `process_run` calls `detector.run_page` for every page, in order.
4. **Store.** The result JSON, the raw model answer and the time are saved per page. The UI polls `GET /api/runs/{id}` and shows pages as they finish.

### The detector

```mermaid
flowchart TD
    A["Page image + run settings"] --> P["render_prompt: fill placeholders,<br/>append the JSON-format footer"]
    P --> S["build_schema for the mode"]
    S --> T1["Attempt 1<br/>schema-constrained"]
    T1 -->|"valid JSON"| N["normalize_result"]
    T1 -->|"broken or cut off"| T2["Attempt 2<br/>schema, small temperature,<br/>repeat penalty"]
    T2 -->|"valid JSON"| N
    T2 -->|"broken or cut off"| T3["Attempt 3<br/>free-form JSON, no schema"]
    T3 -->|"valid JSON"| N
    T3 -->|"broken or cut off"| R{"Complete boxes<br/>in any attempt?"}
    R -->|"yes"| W["Partial result with a warning"]
    R -->|"no"| E["Page error with the reason"]
    N --> OUT["Stored result"]
    W --> OUT
```

| Attempt | Constraint | Why |
|---|---|---|
| 1 | JSON-schema constrained answer | Normally enough |
| 2 | Same schema, slight temperature and repeat penalty | Breaks repetition loops |
| 3 | Free-form JSON, no schema | For models that cannot follow a schema |

A broken or cut-off answer is not thrown away: `schemas.salvage` recovers every complete box in it, and the first such recovery is used if no later attempt succeeds. A token cap, a per-call timeout and loop detection in `ollama_client` stop a model that never finishes.

### What differs between the two modes

| | `stamp` | `general` |
|---|---|---|
| Model answers with | `{"has_stamp": bool, "stamps": [{x1, y1, x2, y2 (, text)}]}` | `{"has_object": bool, "objects": [{x1, y1, x2, y2, label}]}` |
| Box limit (`MAX_DETECTIONS`) | 10 | 30 |
| Extra field | `text` when *Extract text* is on | `label`, always |
| Prompt placeholders | `{text_instruction}` | `{query}` |
| Stored result | `detections` with `label: "stamp"` | `detections` with the model's labels |

Both are flat on purpose: small objects with the coordinates first, so that a truncated answer still contains usable boxes. `normalize_result` converts either answer into the one stored format and drops unreadable, zero-area and repeated boxes.

## Data model

```mermaid
erDiagram
    RUNS ||--o{ PAGES : has
    RUNS ||--o{ AI_CALLS : logs
    PAGES ||--o{ AI_CALLS : "made for"

    RUNS {
        int id PK
        text filename "uploaded names, comma separated"
        text model
        text mode "stamp or general"
        text query "general mode: what to find"
        text system_prompt
        text agent_prompt "the user prompt"
        real temperature
        int extract_text
        int dpi
        text coord_mode
        int max_tokens
        int page_timeout
        text sources_json "stored files in upload order"
        text status "pending running done error cancelled"
        int total_pages
        text error
        text created_at
    }
    PAGES {
        int id PK
        int run_id FK
        int page_no
        text source "contract.pdf p.2 or scan1.jpg"
        int width
        int height
        text status "pending running done error"
        text result_json
        text raw_response "live output, then the last model answer"
        text error
        real seconds
    }
    AI_CALLS {
        int id PK
        int run_id FK
        int page_id FK
        int page_no
        text step "e.g. general attempt 1/3"
        text model
        real temperature
        real repeat_penalty
        int used_schema
        int num_predict
        text system_prompt
        text user_prompt
        int image_chars
        text response
        text finish_reason "stop length loop timeout"
        text error
        real seconds
        text created_at
    }
```

Files on disk:

```text
data/
├── history.db
├── uploads/<run_id>/<nnn>_<safe name>   original uploads, in upload order
└── images/<run_id>/page_<n>.png         rendered pages (what the viewer shows)
```

**Migrations.** `db.init_db()` runs at startup. It creates missing tables and adds missing columns with `ALTER TABLE`, so databases made by older versions open as they are; old columns that are no longer used stay in place. Runs that were still `pending` or `running` when the server stopped are marked as errors, because their worker thread no longer exists.

**Older results.** Runs made by earlier versions have `mode` values that no longer exist (`llm`, `falcon`, ...) and results in the old format (`stamp_location` / `stamp_polygon`). They are never reprocessed; the UI reads both formats (`detectionsOf` in `app.js`) and **Reuse settings** maps them to stamp mode.

## Concurrency and cancellation

- `BackgroundTasks` runs `process_run` in a worker thread of the web server's thread pool. Several runs can be processed at once; Ollama queues the model calls itself.
- **Stop** adds the run id to `state.CANCELLED`. The worker checks it between pages and the Ollama client checks it while streaming; each raises `Cancelled`, which marks the run as cancelled.
- Each database access opens its own short-lived SQLite connection (`db.db()`), so threads never share a connection.
- The label stored with each logged call (`step`) is kept in a thread-local variable (`ollama_client.set_step`), so calls from different threads do not mix.

## Coordinates and units

| Where | System |
|---|---|
| What the model answers | `[x1, y1, x2, y2]` in the coordinate system chosen for the run: 0-1000, absolute pixels, or 0-1 (`coord_mode`) |
| Stored result | The model's numbers as given, together with `coord_mode` in the run |
| Viewer | Converts to pixels of the page image when drawing. *Interpret coordinates as* re-reads a run in another system without re-running it |
| *Download JSON* | Pixels (`box_px`) and normalised 0-1 (`box_norm`) |

## Error handling

| Situation | Behaviour |
|---|---|
| Ollama not reachable | The page fails with a clear message; retries stop immediately |
| Model answer is not valid JSON | Retry with looser settings, otherwise recover complete boxes, otherwise page error with the reason |
| Model repeats itself forever | Loop detection ends the call; the token cap and the timeout are the hard limits |
| A call exceeds the timeout | The call ends with `timeout`; the next attempt starts. The first call of a run also includes loading the model into memory |
| Unreadable upload | The run stops with an error naming the file |
| Server restarted during a run | The run and its unfinished pages are marked as errors on the next start |

## Security notes

- There is no authentication; the server binds to `127.0.0.1` by default. Do not expose it to untrusted networks.
- Uploaded filenames are reduced to a safe character set before they are written to disk, and only `.pdf`, `.jpg`, `.jpeg` and `.png` are accepted.
- Model output is treated as data: it is parsed as JSON and never executed.
- Model output and file names are inserted into the page with `textContent`, never as HTML. The few HTML templates in `app.js` only contain values the server generates itself (status labels, counts, image paths).

## Design decisions

| Decision | Reason |
|---|---|
| Two modes that differ only by prompt | Detecting stamps and detecting "anything you describe" need the same machinery. One code path is simpler to run, debug and compare |
| No separate detector model (Falcon Perception) | In the author's tests it gave the same results as the vision model alone, and it needed an NVIDIA GPU and a large extra install |
| Boxes shown as returned, no image-processing refinement | An earlier version refined boxes by measuring ink with OpenCV; in the author's tests that was less accurate than the model's own boxes, and it hid the real difference between models |
| SQLite and a thread, not a job queue | One user, one machine; no moving parts to install. A restart interrupting a run is an accepted trade-off |
| Prompts served by the API | One copy of each prompt, so the UI and backend cannot drift apart |
| Flat answer format with coordinates first | Small models follow it reliably, and a truncated answer is still usable |
| Vanilla JS, no build step | The UI is small; `git clone` and `python -m app` is the whole setup |
| Every model call logged | Makes wrong results diagnosable: you can see exactly what the model was asked and what it said |

## Extending

- **New option with the same kind of boxes:** add an entry to `MODES` in `app/prompts.py`, an `<option>` in `app/static/index.html` and the name in `modeName` / `PROMPTS` in `app/static/app.js`.
- **New answer layout** (extra fields per box): add the mode to `WIRE` in `app/schemas.py` and handle it in `build_schema`, `render_prompt` and `normalize_result`; raise its limit in `MAX_DETECTIONS` in `app/config.py`.
- **A different backend than Ollama:** replace `ollama_client.call_ollama` (same arguments, returns `(text, finish_reason)`); nothing else talks to the model.
