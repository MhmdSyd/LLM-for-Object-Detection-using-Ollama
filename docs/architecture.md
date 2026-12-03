# Architecture

This document explains how Stamp Detector is built: the components, how a request flows through them, the data model, and how to extend it. For installation and usage see the [README](../README.md).

## Design principles

- **One process, no infrastructure.** FastAPI serves the API and the UI; a background thread does the work; SQLite stores everything. There is no queue, broker, container or build step to set up.
- **Local first.** Models run in Ollama (and optionally PyTorch) on the user's machine. Documents never leave it.
- **Show the real output.** In the *Falcon + Gemma* option the detector's boxes are displayed exactly as returned. Nothing is measured, trimmed, merged or re-checked afterwards, so a comparison between models is a comparison of the models, not of post-processing.
- **Everything is reproducible.** A run stores the prompts and options it was started with, and every model call is logged with its complete prompt and answer.
- **Fail soft, say why.** Broken model answers are retried or partially recovered; Falcon problems fall back to Gemma; every fallback is written into the page log.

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
        subgraph Detectors["detectors/"]
            FG["falcon_gemma.py<br/>option 1"]
            VO["vision_only.py<br/>option 2"]
            FAL["falcon.py<br/>Falcon wrapper"]
            GG["gemma_grounding.py<br/>box_2d prompt and parser"]
        end
        OC["ollama_client.py<br/>streaming calls, logging"]
        SCH["schemas.py<br/>schema, parsing, recovery"]
        DBM["db.py<br/>SQLite and migrations"]
        STATE["state.py<br/>cancel flag"]
        PROMPTS["prompts.py<br/>built-in prompts"]
    end

    subgraph External["On this machine"]
        OLLAMA["Ollama<br/>vision models"]
        TORCH["PyTorch + Falcon Perception<br/>NVIDIA GPU, optional"]
        DISK[("data/<br/>history.db, uploads, images")]
    end

    UI <-->|"HTTP / JSON"| MAIN
    MAIN --> ROUTES
    ROUTES -->|"BackgroundTasks"| PIPE
    ROUTES --> DBM
    ROUTES --> PROMPTS
    PIPE --> FG
    PIPE --> VO
    FG --> FAL
    FG --> GG
    GG --> OC
    VO --> OC
    VO --> SCH
    OC --> SCH
    OC -->|"HTTP, streaming"| OLLAMA
    FAL --> TORCH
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
| `app/pipeline.py` | `process_run`: renders PDFs/images to `page_<n>.png`, calls the detector for each page, saves results, handles stop and errors |
| `app/detectors/falcon_gemma.py` | Option 1. Chooses the backend (auto, Falcon, Gemma), runs one call per query, builds the result |
| `app/detectors/falcon.py` | Falcon Perception wrapper: lazy loading, a lock so one GPU job runs at a time, status for the UI |
| `app/detectors/gemma_grounding.py` | The grounding prompt for Gemma and the parser for its `box_2d` answers |
| `app/detectors/vision_only.py` | Option 2. Up to three attempts per page with progressively looser constraints, then recovery |
| `app/ollama_client.py` | `call_ollama`: streams from `/api/chat`, enforces timeout and token cap, detects repetition loops, honours Stop, and writes every call to `ai_calls` |
| `app/schemas.py` | JSON schema for the model, prompt placeholders, normalising an answer into a result, recovering complete boxes from a cut-off answer |
| `app/db.py` | Connection helper, table creation, migrations for databases made by older versions |
| `app/config.py` | Paths, limits and environment variables |
| `app/state.py` | `CANCELLED` set and the `Cancelled` exception, shared between request threads and the worker |
| `app/prompts.py` | The only copy of the built-in prompts; served by `/api/prompt-defaults` |

Dependencies point one way: `routes -> pipeline -> detectors -> ollama_client -> schemas/db/config/state`. Nothing below `routes` imports FastAPI.

## Request lifecycle

```mermaid
sequenceDiagram
    participant B as Browser
    participant R as routes.py
    participant W as pipeline.py (worker thread)
    participant D as detector
    participant M as Falcon or Ollama
    participant S as SQLite and data/

    B->>R: POST /api/runs (files, settings)
    R->>R: validate files and settings
    R->>S: insert run, save uploads
    R-->>B: run_id
    R->>W: BackgroundTasks.add_task(process_run)
    W->>S: count pages, then render PDFs and images to PNG
    loop each page
        W->>D: run_page(run_id, page, run, image_path)
        D->>M: detect (query or prompt)
        M-->>D: boxes or JSON text
        D->>S: log the call (prompts and full answer)
        D-->>W: result, log text, error
        W->>S: save result and timing
    end
    W->>S: run status = done
    loop every 1.5 s while running
        B->>R: GET /api/runs/{id}
        R->>S: read run, pages, results
        R-->>B: JSON
    end
```

1. **Upload.** `create_run` checks the extensions (PDF, JPG, PNG) *before* creating anything, so a bad file rejects the whole upload. It stores the settings (and any edited prompts) in the `runs` row and the files in `data/uploads/<run>/`.
2. **Render.** `pipeline.render_sources` turns each PDF page (at the chosen DPI) and each image into a PNG. Images get EXIF rotation applied, transparency flattened onto white, and are scaled down if larger than 4096 px. One `pages` row is created per page with its source name.
3. **Detect.** `process_run` looks up the detector for the run's `mode` in `DETECTORS` and calls it for every page, in order.
4. **Store.** Result JSON, the raw log text and the time are saved per page. The UI polls `GET /api/runs/{id}` and shows pages as they finish.

### The two detectors

**Falcon + Gemma** (`falcon_gemma.run_page`)

```mermaid
flowchart TD
    A["Page image and query list"] --> B{"Backend setting"}
    B -->|"auto or falcon"| C["Falcon loadable?"]
    B -->|"gemma"| G
    C -->|"yes"| F["Falcon: one call per query"]
    C -->|"no, auto"| G["Gemma grounding: one Ollama call per query"]
    C -->|"no, falcon only"| E["Page error: Falcon is not available"]
    F -->|"error, auto"| G
    F -->|"error, falcon only"| E2["Page error: Falcon failed"]
    F --> R["Boxes exactly as returned"]
    G --> R
    R --> OUT["Result: boxes, polygons, query and backend per box"]
```

Gemma's answer is `[y_min, x_min, y_max, x_max]` on a 0-1000 scale; the only transformation is converting that to pixels of the page image. Several queries (`stamp, seal`) are run separately and **every returned box is kept**, with the query that produced it.

**Vision model only** (`vision_only.run_page`) makes up to three attempts per page:

| Attempt | Constraint | Why |
|---|---|---|
| 1 | JSON-schema constrained answer | Normally enough |
| 2 | Same schema, slight temperature and repeat penalty | Breaks repetition loops |
| 3 | Free-form JSON, no schema | For models that cannot follow a schema |

If an attempt produces broken or cut-off JSON, the complete boxes in it are recovered (`schemas.salvage`) and used if no later attempt succeeds, with a warning in the result. A hard token cap, a page timeout and loop detection in `ollama_client` stop a model that never finishes.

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
        text mode "falcon or llm"
        text system_prompt
        text agent_prompt
        real temperature
        int extract_text
        int dpi
        text coord_mode
        int max_tokens
        int page_timeout
        text extra_json "detector options and edited prompts"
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
        text raw_response "live log or last model answer"
        text error
        real seconds
    }
    AI_CALLS {
        int id PK
        int run_id FK
        int page_id FK
        int page_no
        text step "e.g. gemma grounding 'stamp'"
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

**Migrations.** `db.init_db()` runs at startup. It creates missing tables and adds missing columns with `ALTER TABLE`, so databases made by older versions open as they are (old unused columns stay). Runs that were still `pending` or `running` when the server stopped are marked as errors, because their worker thread no longer exists.

## Concurrency and cancellation

- `BackgroundTasks` runs `process_run` in a worker thread of the web server's thread pool. Several runs can be processed at once; Ollama queues the model calls itself.
- **Falcon** is guarded by a lock so only one GPU job runs at a time, and it is loaded once and reused.
- **Stop** adds the run id to `state.CANCELLED`. The worker checks it between pages, the Ollama client checks it while streaming, and the Falcon path checks it between queries; each raises `Cancelled`, which marks the run as cancelled.
- Each database access opens its own short-lived SQLite connection (`db.db()`), so threads never share a connection.
- The label stored with each logged call (`step`) is kept in a thread-local variable (`ollama_client.set_step`), so calls from different threads do not mix.

## Coordinates and units

| Where | System |
|---|---|
| Stored results of *Falcon + Gemma* | Pixels of the page image, origin top-left |
| Gemma grounding answer | `[y_min, x_min, y_max, x_max]`, 0-1000 (converted to pixels on arrival) |
| Vision model only | `[x1, y1, x2, y2]` in the coordinate system chosen for the run (0-1000, pixels or 0-1). `coord_mode` is stored with the run so the viewer interprets old runs correctly |
| *Download JSON* | Always pixels |

## Error handling

| Situation | Behaviour |
|---|---|
| Ollama not reachable | The page fails with a clear message; retries stop immediately |
| Model answer is not valid JSON | Retry with looser settings, otherwise recover complete boxes, otherwise page error with the reason |
| Model repeats itself forever | Loop detection ends the call; the token cap and page timeout are the hard limits |
| Falcon cannot load or fails (*Auto*) | Falls back to Gemma grounding for that page; the reason is in the page log |
| Falcon cannot load (*Falcon only*) | Page error: `Falcon is not available: <reason>` |
| Unreadable upload | The run stops with an error naming the file |
| Server restarted during a run | The run and its unfinished pages are marked as errors on the next start |

## Adding a detector

A detector is one function:

```python
def run_page(run_id: int, page: dict, run: dict, img_path: Path) -> tuple[dict | None, str | None, str | None]:
    """Return (result, log_text, error). `result` is None on failure."""
```

- `page` has `id`, `page_no`, `width`, `height`; `run` has the stored settings, with `run["extra"]` holding the detector options sent by the UI.
- Call models through `ollama_client.call_ollama` (and label the call with `set_step(...)`) so the call is logged, can be stopped and has a timeout.
- Raise `Cancelled` (from `app.state`) through; return an error string for anything else.
- Return the same result keys as the existing detectors (`has_stamp`, `stamp_location`, optionally `stamp_polygon`) so the viewer, compare and download work unchanged.

Then:

1. register it in `DETECTORS` in `app/pipeline.py`,
2. add its name to `MODES` in `app/routes.py` (and its option keys to `EXTRA_KEYS`),
3. add an option to the *Detection mode* select in `app/static/index.html` and, if it has settings, show them in `modeChanged()` in `app.js`,
4. add tests with a fake model, as in `tests/test_api.py`.

## Security notes

- There is no authentication; the server binds to `127.0.0.1` by default. Do not expose it to untrusted networks.
- Uploaded filenames are reduced to a safe character set before they are written to disk, and only `.pdf`, `.jpg`, `.jpeg` and `.png` are accepted.
- Model output is treated as data: it is parsed as JSON and never executed.
- Model output and file names are inserted into the page with `textContent`, never as HTML. The few HTML templates in `app.js` only contain values the server generates itself (status labels, counts, image paths).

## Design decisions

| Decision | Reason |
|---|---|
| Boxes shown as returned (no image-processing refinement) | An earlier version refined boxes by measuring the ink with OpenCV; in the author's tests that was less accurate than the models' own boxes, and it hid the real difference between models |
| SQLite and a thread, not a job queue | One user, one machine; no moving parts to install. A restart interrupting a run is an accepted trade-off |
| Prompts served by the API | One copy of each prompt, so the UI and backend cannot drift apart |
| Vanilla JS, no build step | The UI is small; `git clone` and `python -m app` is the whole setup |
| Falcon behind a lazy import | The app runs without PyTorch; Falcon is an upgrade, not a requirement |
| Every model call logged | Makes wrong results diagnosable: you can see exactly what the model was asked and what it said |

## Testing strategy

- **`tests/test_api.py`** drives the real API and worker end to end. `tests/conftest.py` replaces `ollama_client._call_ollama_inner` and the Falcon functions with fakes, so no model, GPU or network is needed.
- **`tests/test_parsing.py`** covers the pure parsing helpers (box parsing, prompt filling, recovery of cut-off answers).
- **`tests/test_db_migration.py`** upgrades a database in the old layout.
- **`tests/ui/`** loads the static files in jsdom with a fake API and checks the interface (modes, uploads, History card, compare, downloads).
- The tests cannot judge detection **accuracy**; that is measured by comparing real models on real documents with the *Compare with* feature.
