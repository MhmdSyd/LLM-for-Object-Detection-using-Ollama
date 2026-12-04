# Stamp & Object Detector

Find **stamps** (or **any object you describe**) in PDFs and images with a local vision model, see the boxes drawn on the page, and **compare different models or settings side by side**.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Runs locally](https://img.shields.io/badge/runs-100%25%20locally-lightgrey)

Everything runs on your own machine: the model is served by [Ollama](https://ollama.com). No document ever leaves your computer.

## Contents

- [What it does](#what-it-does)
- [The two detection options](#the-two-detection-options)
- [Architecture at a glance](#architecture-at-a-glance)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Choosing a model and a coordinate system](#choosing-a-model-and-a-coordinate-system)
- [Configuration](#configuration)
- [Result format](#result-format)
- [Data and the AI log](#data-and-the-ai-log)
- [API](#api)
- [Project layout](#project-layout)
- [Adding another detection option](#adding-another-detection-option)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [License](#license)

## What it does

1. You upload **one or more PDF, JPG or PNG files**. Everything uploaded together becomes **one run**; every PDF page and every image is one page of that run.
2. Each page is sent to a vision model in Ollama, which returns a bounding box for every object it finds.
3. The page is shown with the boxes drawn on it. Every run is kept in a **History** list, so you can reopen it, download its JSON, read the exact prompts and answers of the model, reuse its settings, or **compare it with another run** of the same files.

It was built to answer one practical question: *which model and which prompt find objects most accurately on my documents?* Running the same files with different models or settings and comparing the results is a first-class feature.

### Features

- PDF, JPG and PNG input; many files in one run
- Two detection options: **stamps**, or **anything you describe**
- Any vision model installed in Ollama (tested with Qwen3-VL)
- Every prompt is editable (system prompt and user prompt, separately for each option)
- **Compare with**: overlay a second run's boxes in another colour and see how many match
- **AI log**: every prompt sent to the model and its complete answer, stored per call
- History with JSON download, reuse of settings, stop and delete
- Robust to messy model output: JSON schema, retries, loop detection and recovery of partial answers
- Phone photos are handled correctly (rotation, transparency, very large sizes)

## The two detection options

Both options send the page to the **same Ollama vision model** and read boxes from its answer. They differ only by **prompt** (and by whether each box gets a label).

| | **Stamp detection** (default) | **General object detection** |
|---|---|---|
| Finds | Official stamps and seals: round, oval, rectangular, triangular, diamond, hexagonal or irregular ink stamps (not signatures or logos) | Whatever you describe in **What to find**, e.g. `person, red car, traffic sign` |
| You provide | Nothing extra | The *What to find* text |
| Each box has | The label `stamp`, and optionally the text read inside the stamp (*Extract text*) | A label naming the object (`dog`, `red car`, ...) |
| Boxes per page | Up to 10 | Up to 30 |
| System prompt | *"You are a precise document-analysis assistant ... detect official stamps ..."* | *"You are a precise visual-detection assistant ..."* |
| User prompt placeholders | `{width} {height} {coord_hint} {text_instruction}` | `{width} {height} {coord_hint} {query}` |

Each option keeps its own system prompt and user prompt in the settings; edits are remembered while you switch between them, and **Reset prompts** restores the ones of the current option. The JSON format the model must answer with is added automatically, so an edited prompt cannot break it.

## Architecture at a glance

```mermaid
flowchart LR
    UI["Browser UI<br/>(static HTML, CSS, JS)"] -->|"upload files, poll results"| API["FastAPI<br/>routes.py"]
    API -->|"BackgroundTasks"| WORKER["Worker<br/>pipeline.py"]
    WORKER -->|"PDF pages and images to PNG"| FILES[("data/<br/>images and uploads")]
    WORKER -->|"one page at a time"| DET["Detector<br/>detector.py"]
    DET -->|"prompt + page image"| OLLAMA["Ollama<br/>vision model"]
    OLLAMA -.->|"every call logged"| DB[("SQLite<br/>history.db")]
    DET -->|"boxes and labels"| WORKER
    WORKER -->|"results"| DB
    API -->|"read"| DB
```

A single Python process serves the API and the UI; there is no queue, broker or build step. The worker runs each run in a background thread, one page at a time. More detail, the data model and the request lifecycle are in **[docs/architecture.md](docs/architecture.md)**.

### Components

| Component | Where | Role |
|---|---|---|
| **Web UI** | `app/static/` | Single-page app in plain HTML/CSS/JS (no build step): upload, settings, history, viewer, compare |
| **API** | `app/routes.py`, `app/main.py` | FastAPI endpoints for runs, history, models and defaults |
| **Worker** | `app/pipeline.py` | Turns files into page images, runs the detector page by page, stores results, handles stop |
| **Detector** | `app/detector.py` | Sends a page to the model; up to three attempts per page, then recovery of partial answers |
| **Ollama client** | `app/ollama_client.py` | Streaming chat calls with timeout, token cap, loop detection and cancel; logs every call |
| **Parsing** | `app/schemas.py` | JSON schema, prompt rendering, normalising the model's answer into the stored result |
| **Prompts** | `app/prompts.py` | The only copy of the built-in prompts of both options; the UI loads them from the API |
| **Storage** | `app/db.py`, `app/config.py` | SQLite (`runs`, `pages`, `ai_calls`) and the `data/` folder |

### Technology

| Layer | Used |
|---|---|
| Web framework | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) |
| Model serving | [Ollama](https://ollama.com) (HTTP, streaming) |
| PDF rendering | [PyMuPDF](https://pymupdf.readthedocs.io) |
| Image loading | [Pillow](https://python-pillow.org) |
| HTTP client | [httpx](https://www.python-httpx.org) |
| Database | SQLite (standard library) |
| Frontend | Vanilla JavaScript, no framework, no bundler |

## Quick start

### 1. Prerequisites

- **Python 3.10 or newer**
- **[Ollama](https://ollama.com/download)**, installed and running, with a *vision* model:
  ```bash
  ollama pull qwen3-vl:8b-instruct-q8_0     # tested; any other vision model works too
  ```
  Use a recent Ollama version; new model families need it.

### 2. Install

```bash
git clone https://github.com/<your-user>/stamp-detector.git
cd stamp-detector

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run

```bash
python -m app
# or: uvicorn app.main:app --port 8080
```

Open **http://127.0.0.1:8080**.

### 4. First run

1. Pick your vision model in **Vision model**.
2. Choose one or more files.
3. Choose **Stamp detection**, or **General object detection** and type what to find.
4. Press **Analyze**. Pages appear as they finish; click a thumbnail to see its boxes.

## Using the app

**Settings (left column)**

| Setting | Meaning |
|---|---|
| Vision model | Any model installed in Ollama (vision-capable ones are listed first) |
| Detection mode | *Stamp detection* or *General object detection* |
| What to find | General mode only: the objects to look for, separated by commas |
| Temperature | Randomness of the model (starts at 0) |
| PDF render DPI | Resolution used to turn PDF pages into images. Starts at **200**; images keep their own size |
| Max tokens per page | Cap on the length of one model answer. Starts at **2048** |
| Timeout per page (s) | Time limit for one model call. Starts at **60** (see [Troubleshooting](#troubleshooting)) |
| Coordinate system | The coordinates the model answers in; see the next section |
| Extract text | Stamp mode only: also read the text printed inside each stamp |
| System prompt, User prompt | Editable, separately for each detection mode |
| Files | One or more PDF, JPG, PNG. One upload = one run |

**Viewer (right column)**

- Thumbnails of the pages with the number of objects found; the page title shows the source file (`contract.pdf p.2`, `scan1.jpg`)
- Boxes are drawn in red; in general mode each box carries its label (`1 dog`, `2 red car`)
- **Compare with**: choose another run of the same files. Its boxes are drawn in orange and a line shows how many objects each run found and how many match (the boxes overlap by at least 50%)
- **Reuse settings**: copy a past run's settings (model, mode, query, prompts, options) back into the form
- **Download JSON**: boxes in pixels. **AI log**: every prompt and answer of the run. **Stop**: cancel a running run
- The **History** card lists the latest 100 runs and scrolls inside a card limited to 700 px

**Comparing, step by step:** run the files once (for example with one model or prompt), run the same files again with another model or an edited prompt, open one run and choose the other in **Compare with**.

## Choosing a model and a coordinate system

The prompt asks the model for `x1, y1, x2, y2` (top-left and bottom-right corner) in the coordinate system you choose, and the app converts them to pixels for drawing.

| Model family | Set *Coordinate system* to |
|---|---|
| **Qwen3-VL** | *Normalized 0-1000* (default) |
| Qwen2.5-VL and other models that answer in pixels | *Absolute pixels* |
| Models that answer between 0 and 1 | *Normalized 0-1* |

If boxes look shifted or stretched on every page, the coordinate system is wrong for that model. The **Interpret coordinates as** switch above the page image lets you re-read an existing run in another system without running it again. Models that were trained on a different box layout than `x1, y1, x2, y2` may follow the prompt less accurately; compare models on your own documents with **Compare with**.

## Configuration

All settings are optional environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama runs |
| `HOST` | `127.0.0.1` | Interface for `python -m app` (see the security note below) |
| `PORT` | `8080` | Port for `python -m app` |
| `STAMP_DATA_DIR` | `./data` | Where the database, uploads and page images are stored |

The starting values of the settings (DPI, tokens, timeout, ...) are defined in `app/config.py`; the built-in prompts in `app/prompts.py`.

> **Security note:** the app has no login. It listens on `127.0.0.1` by default; do not expose it to a network you do not trust. Uploaded files are stored under `data/`.

## Result format

Each page stores one JSON result, the same for both options:

```json
{
  "page": 1,
  "mode": "general",
  "has_object": true,
  "detections": [
    { "label": "dog",     "box": [[100, 200], [300, 400]] },
    { "label": "red car", "box": [[500, 100], [700, 300]] }
  ]
}
```

`box` is `[top-left, bottom-right]` in the coordinate system the run used (`coord_mode` in the run). Stamp results have `"label": "stamp"` and, with *Extract text* on, a `"text"` field. A partial answer recovered from a broken one carries a `"warning"`. **Download JSON** exports every page with boxes in pixels and normalised 0-1:

```json
[{ "page": 1, "source": "scan1.jpg", "page_width": 1654, "page_height": 2339, "found": true,
   "detections": [{ "label": "dog", "box_px": [165, 468, 496, 936], "box_norm": [0.1, 0.2, 0.3, 0.4] }] }]
```

Runs made by older versions of the app keep their old result format and still open normally.

## Data and the AI log

Everything is kept in `data/` (or `STAMP_DATA_DIR`):

```text
data/
├── history.db                 SQLite: runs, pages, ai_calls
├── uploads/<run>/001_name.pdf the files you uploaded
└── images/<run>/page_<n>.png  the rendered pages shown in the viewer
```

The `ai_calls` table keeps **one row per model call**: the step (`stamp attempt 1/3`, `general attempt 2/3`, ...), model, settings, system and user prompt, the **complete response**, why it stopped, any error and the time taken. Read it with the **AI log** button, `GET /api/runs/{id}/ai_calls`, or directly:

```bash
sqlite3 data/history.db "SELECT page_no, step, finish_reason, response FROM ai_calls WHERE run_id = 1 ORDER BY id;"
```

Images sent to the model are not stored in the log (only their size). Deleting a run deletes its files and rows.

## API

A summary; the full reference with examples is in **[docs/api.md](docs/api.md)**. Interactive docs are served at `/docs` while the app runs.

| Method and path | Purpose |
|---|---|
| `POST /api/runs` | Start a run from one or more files and the chosen settings |
| `GET /api/runs` | The latest 100 runs |
| `GET /api/runs/{id}` | One run with its pages and results |
| `GET /api/runs/{id}/ai_calls` | The AI log (optional `?page=N`) |
| `POST /api/runs/{id}/cancel` | Stop a running run |
| `DELETE /api/runs/{id}` | Delete a run and its files |
| `GET /api/models` | Ollama models (vision-capable first) |
| `GET /api/defaults` | Both detection options with their built-in prompts, and the starting settings |

## Project layout

```text
stamp-detector/
├── app/
│   ├── main.py              FastAPI app: routes, static files, page images
│   ├── routes.py            REST API
│   ├── pipeline.py          worker: files -> pages -> detector -> results
│   ├── detector.py          one page -> the model -> boxes (3 attempts, recovery)
│   ├── ollama_client.py     streaming Ollama calls + the AI call log
│   ├── schemas.py           JSON schema, prompt rendering, answer parsing
│   ├── prompts.py           built-in prompts of both options (single source of truth)
│   ├── db.py                SQLite access and migrations
│   ├── config.py            paths, limits, starting settings, environment variables
│   ├── state.py             cancellation flag shared with the worker
│   └── static/              index.html, style.css, app.js
├── docs/                    architecture.md, api.md
├── requirements.txt
├── LICENSE
└── README.md
```

## Adding another detection option

The options are just entries in `MODES` in `app/prompts.py`: a label, a system prompt and a user prompt. A new option that returns the same kind of boxes only needs an entry there, an `<option>` in the *Detection mode* select in `app/static/index.html`, and a line for it in `PROMPTS` / `modeName` in `app/static/app.js`. If it needs a different answer layout from the model (for example extra fields per box), add it to `WIRE`, `build_schema`, `render_prompt` and `normalize_result` in `app/schemas.py`. See [docs/architecture.md](docs/architecture.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| *Cannot reach Ollama* / empty model list | Start Ollama (`ollama serve` or the desktop app); set `OLLAMA_URL` if it runs elsewhere |
| A model is missing from the list | `ollama pull <name>`; vision-capable models are listed first |
| The first page fails with a timeout | The timeout (60 s) applies to each model call, and the first call also includes **loading the model into memory**. Raise *Timeout per page* once, or load the model first (`ollama run <name>`). Ollama keeps it loaded for 10 minutes |
| Boxes look shifted or stretched on every page | The coordinate system does not match the model; see [Choosing a model](#choosing-a-model-and-a-coordinate-system) |
| Too many or too few objects in general mode | Make *What to find* more specific, or edit the user prompt; compare variants with **Compare with** |
| A page shows an error | Open *Raw model response* under the page image and the **AI log**; they contain the model's exact answer |
| Run stuck after a restart | Runs interrupted by a restart are marked as errors automatically when the app starts again |

## Limitations

- Accuracy depends on the model and the prompt. Language models can place boxes imprecisely, especially around small objects; compare models on your own documents before relying on one.
- The boxes are shown exactly as the model returns them; nothing corrects them afterwards.
- There is no authentication and no multi-user separation; it is a local tool.
- Runs are processed inside the app process; a restart interrupts a running run.
- The History list shows the latest 100 runs.
- Boxes per page are capped (10 for stamps, 30 for general objects) so that a model cannot loop on endless boxes.

## License

[MIT](LICENSE). **The models are not included and have their own licenses** (Qwen, Gemma and others); check them before using a model commercially. PyMuPDF is dual-licensed (AGPL / commercial), which matters if you redistribute this app as a service.
