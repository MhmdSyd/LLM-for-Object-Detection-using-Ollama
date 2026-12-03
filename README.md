# Stamp Detector

Find **stamps and seals** in PDFs and images with local AI models, see them drawn on the page, and **compare different models side by side**.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Runs locally](<https://img.shields.io/badge/runs-100%25%20locally-lightgrey>)

Everything runs on your own machine: the models are served by [Ollama](https://ollama.com), optionally together with [Falcon Perception](https://huggingface.co/tiiuae/Falcon-Perception) on an NVIDIA GPU. No document ever leaves your computer.

## Contents

- [Stamp Detector](#stamp-detector)
  - [Contents](#contents)
  - [What it does](#what-it-does)
    - [Features](#features)
  - [Two detection options](#two-detection-options)
  - [Architecture at a glance](#architecture-at-a-glance)
    - [Components](#components)
    - [Technology](#technology)
  - [Quick start](#quick-start)
    - [1. Prerequisites](#1-prerequisites)
    - [2. Install](#2-install)
    - [3. Run](#3-run)
    - [4. First run](#4-first-run)
  - [Using the app](#using-the-app)
  - [Falcon setup (optional)](#falcon-setup-optional)
  - [Configuration](#configuration)
  - [Result format](#result-format)
  - [Data and the AI log](#data-and-the-ai-log)
  - [API](#api)
  - [Project layout](#project-layout)
  - [Development and tests](#development-and-tests)
  - [Troubleshooting](#troubleshooting)
  - [Limitations](#limitations)
  - [Credits and licenses](#credits-and-licenses)

## What it does

1. You upload **one or more PDF, JPG or PNG files**. Everything uploaded together becomes **one run**; every PDF page and every image is one page of that run.
2. For each page, a detector finds the stamps and returns a bounding box for each one.
3. The page is shown with the boxes drawn on it. Every run is stored in a **History** list, so you can reopen it, download its JSON, read the exact prompts and answers of the AI, reuse its settings, or **compare it with another run** of the same files.

It was built to answer one practical question: *which model finds stamps most accurately on my documents?* So running the same files through different models and settings, and comparing the results, is a first-class feature.

### Features

- PDF, JPG and PNG input; many files in one run
- Two detection options, selectable per run (see below)
- Works with any vision model installed in Ollama (Gemma, Qwen3-VL, ...)
- Every prompt is editable in the UI (system prompt, detection prompts, detector query)
- **Compare with**: overlay a second run's boxes in another colour and see how many match
- **AI log**: every prompt sent to a model and its complete answer, stored per call
- History with download (JSON), reuse of settings, stop and delete
- Robust to messy model output: JSON schema, retries, loop detection and recovery of partial answers
- Phone photos are handled correctly (rotation, transparency, very large sizes)

## Two detection options

|                               | **Falcon + Gemma** (default)                                                                         | **Vision model only**                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Who finds the stamps          | A *detector*: **Falcon Perception** (GPU) or **Gemma grounding** (through Ollama)            | The Ollama vision model you choose, in one prompt                            |
| Output                        | The detector's boxes, **shown exactly as returned** (no measuring, trimming, merging or re-checking) | Boxes the model writes itself, optionally with the text inside each stamp    |
| Model calls per page          | Falcon: none. Gemma grounding: one per query                                                               | One (up to three attempts if the answer is broken)                           |
| Needs                         | Falcon: NVIDIA GPU and extra install. Gemma grounding: only Ollama                                         | Only Ollama                                                                  |
| Box format the model must use | Gemma: `box_2d` = `[y_min, x_min, y_max, x_max]`, 0-1000                                               | `x1, y1, x2, y2` in a coordinate system you choose (0-1000, pixels or 0-1) |

**Detector backend** (Falcon + Gemma option): *Auto* uses Falcon if it can load and otherwise falls back to Gemma grounding, *Falcon only* fails with a clear error if Falcon cannot run, *Gemma grounding only* never uses Falcon.

**Which model family goes where?** The Gemma grounding backend asks for Gemma's own box format, so use it with Gemma models. Other families answer in other formats (for example **Qwen3-VL** answers `[x1, y1, x2, y2]` on a 0-1000 scale), so use them with **Vision model only** and set the coordinate system to *0-1000*. Comparing models fairly means asking each one in the format it was trained on.

## Architecture at a glance

```mermaid
flowchart LR
    UI["Browser UI<br/>(static HTML, CSS, JS)"] -->|"upload files, poll results"| API["FastAPI<br/>routes.py"]
    API -->|"BackgroundTasks"| WORKER["Worker<br/>pipeline.py"]
    WORKER -->|"PDF pages and images to PNG"| FILES[("data/<br/>images and uploads")]
    WORKER --> DET{"Detector<br/>by run mode"}
    DET -->|"Falcon + Gemma"| FG["falcon_gemma.py"]
    DET -->|"Vision model only"| VO["vision_only.py"]
    FG -->|"GPU, PyTorch"| FALCON["Falcon Perception"]
    FG -->|"grounding prompt"| OLLAMA["Ollama<br/>vision model"]
    VO --> OLLAMA
    OLLAMA -.->|"every call logged"| DB[("SQLite<br/>history.db")]
    WORKER -->|"results"| DB
    API -->|"read"| DB
```

A single Python process serves the API and the UI; there is no queue, broker or build step. The worker runs each run in a background thread, one page at a time. Details, the data model, the request lifecycle and how to add a new detector are in **[docs/architecture.md](docs/architecture.md)**.

### Components

| Component               | Where                              | Role                                                                                                                                |
| ----------------------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Web UI**        | `app/static/`                    | Single-page app in plain HTML/CSS/JS (no build step): upload, settings, history, viewer, compare                                    |
| **API**           | `app/routes.py`, `app/main.py` | FastAPI endpoints for runs, history, models, prompts and the Falcon check                                                           |
| **Worker**        | `app/pipeline.py`                | Turns files into page images, runs the detector page by page, stores results, handles stop                                          |
| **Detectors**     | `app/detectors/`                 | `falcon_gemma.py` (option 1), `vision_only.py` (option 2), plus `falcon.py` (Falcon model wrapper) and `gemma_grounding.py` |
| **Ollama client** | `app/ollama_client.py`           | Streaming chat calls with timeout, loop detection and cancel; logs every call                                                       |
| **Parsing**       | `app/schemas.py`                 | JSON schema, prompt rendering, answer normalising and recovery of cut-off answers                                                   |
| **Storage**       | `app/db.py`, `app/config.py`   | SQLite (`runs`, `pages`, `ai_calls`) and the `data/` folder                                                                 |
| **Prompts**       | `app/prompts.py`                 | The only copy of the built-in prompts; the UI loads them from the API                                                               |

### Technology

| Layer                      | Used                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| Web framework              | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org)                       |
| Model serving              | [Ollama](https://ollama.com) (HTTP, streaming)                                                    |
| Object detector (optional) | [Falcon Perception](https://huggingface.co/tiiuae/Falcon-Perception) via PyTorch and Transformers |
| PDF rendering              | [PyMuPDF](https://pymupdf.readthedocs.io)                                                         |
| Image loading              | [Pillow](https://python-pillow.org)                                                               |
| HTTP client                | [httpx](https://www.python-httpx.org)                                                             |
| Database                   | SQLite (standard library)                                                                        |
| Frontend                   | Vanilla JavaScript, no framework, no bundler                                                     |
| Tests                      | pytest (backend), Node + jsdom (UI)                                                              |

## Quick start

### 1. Prerequisites

- **Python 3.10 or newer**
- **[Ollama](https://ollama.com/download)** installed and running, with at least one *vision* model:
  ```bash
  ollama pull gemma4:12b            # or any other vision model, e.g. qwen3-vl:8b-instruct-q8_0
  ```

  Use a recent Ollama version; new model families need it.
- Falcon Perception is **optional** (see [Falcon setup](#falcon-setup-optional)).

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
# or: uvicorn app.main:app --port 8081
```

Open **http://127.0.0.1:8081**.

### 4. First run

1. Pick a vision model in **Vision model**.
2. Choose one or more files.
3. Leave the detection option on **Falcon + Gemma** with backend *Auto*. Without Falcon installed it uses Gemma grounding through Ollama, so it works right away with a Gemma model.
4. Press **Analyze**. Pages appear as they finish; click a thumbnail to see its boxes.

## Using the app

**Settings (left column)**

| Setting                                       | Meaning                                                                                                                                                                                                              |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vision model                                  | Any model installed in Ollama (vision-capable ones are listed first)                                                                                                                                                 |
| Files                                         | One or more PDF, JPG, PNG. One upload = one run                                                                                                                                                                      |
| Detection mode                                | *Falcon + Gemma* or *Vision model only*                                                                                                                                                                          |
| Detector backend / query / grounding prompt   | Falcon + Gemma only: which detector, what to look for (`stamp`, or `stamp, seal` for several), and the Gemma grounding prompt (`{q}` = the query). Press **Check Falcon** to see whether Falcon can load |
| Agent prompt, Coordinate system, Extract text | Vision model only: the prompt, the coordinate system the model answers in, and whether it also reads the text in each stamp                                                                                          |
| System prompt                                 | Sent to the model with every call                                                                                                                                                                                    |
| Temperature, Max tokens, Timeout per page     | Generation limits for the model calls                                                                                                                                                                                |
| PDF render DPI                                | Resolution used to turn PDF pages into images (images keep their own size)                                                                                                                                           |
| Reset prompts                                 | Restore every built-in prompt                                                                                                                                                                                        |

**Viewer (right column)**

- Thumbnails of the pages; the page title shows the source file (`contract.pdf p.2`, `scan1.jpg`)
- Boxes are drawn in red
- **Compare with**: choose another run of the same files. Its boxes are drawn in orange and a line shows the stamp count of each run and how many boxes match (they overlap by at least 50%)
- **Reuse settings**: copy a past run's settings (model, mode, prompts, options) back into the form
- **Download JSON**: boxes in pixels. **AI log**: every prompt and answer of the run. **Stop**: cancel a running run
- The **History** card lists the latest 100 runs (it scrolls inside a card limited to 700 px)

**Comparing models, step by step**

1. Run the files once with option A (for example Vision model only with Qwen3-VL).
2. Run the same files with option B (for example Falcon + Gemma, Falcon only).
3. Open run A and choose run B in **Compare with**.

## Falcon setup (optional)

Falcon Perception is a small model that finds objects from a text query and returns boxes. It runs through **PyTorch on an NVIDIA GPU**, not through Ollama, and is downloaded from Hugging Face on first use (about 1.2 GB).

```bash
# 1) install PyTorch with CUDA (>= 2.5) from https://pytorch.org/get-started/locally/
# 2) then:
pip install -r requirements-falcon.txt
```

Start the app and press **Check Falcon** in the settings. It tries to load the model and tells you why it cannot if something is missing (no GPU, PyTorch not installed, ...). In *Auto* mode a Falcon problem never stops a run: the page falls back to Gemma grounding and the reason is written in the page's *Raw model response* box.

Notes:

- Falcon uses FlexAttention; `torch.compile` can be troublesome on Windows, so it is **off by default on Windows** (`FALCON_COMPILE=1` to enable).
- For denser scenes you can use the RL post-trained weights: `FALCON_REVISION=19-08-2026`.
- Falcon jobs run one at a time, so several runs sharing one GPU wait for each other.
- Falcon boxes are used as returned. Falcon can also return pixel masks; this app does not use them.

## Configuration

All settings are optional environment variables.

| Variable            | Default                           | Purpose                                                       |
| ------------------- | --------------------------------- | ------------------------------------------------------------- |
| `OLLAMA_URL`      | `http://127.0.0.1:11434`        | Where Ollama runs                                             |
| `HOST`            | `127.0.0.1`                     | Interface for `python -m app` (see the security note below) |
| `PORT`            | `8081`                          | Port for `python -m app`                                    |
| `STAMP_DATA_DIR`  | `./data`                        | Where the database, uploads and page images are stored        |
| `FALCON_ID`       | `tiiuae/Falcon-Perception`      | Falcon model on Hugging Face                                  |
| `FALCON_REVISION` | *(default weights)*             | Model revision, e.g. `19-08-2026`                           |
| `FALCON_COMPILE`  | `0` on Windows, `1` elsewhere | `torch.compile` for Falcon                                  |

> **Security note:** the app has no login. It listens on `127.0.0.1` by default; do not expose it to a network you do not trust. Uploaded files are stored under `data/`.

## Result format

Each page stores a JSON result. In pixels of the page image, for the **Falcon + Gemma** option:

```json
{
  "page": 1,
  "has_stamp": true,
  "method": "falcon",
  "detector": { "backend": "falcon", "queries": ["stamp"], "detections": 1 },
  "stamp_location": [[[120, 340], [480, 610]]],
  "stamp_polygon":  [[[120, 340], [480, 340], [480, 610], [120, 610]]],
  "stamp_query":    ["stamp"],
  "stamp_backend":  ["falcon"]
}
```

`stamp_location` holds `[top-left, bottom-right]` per stamp. **Vision model only** results use the same keys but `stamp_location` is in the coordinate system you chose, and `stamp_text` is added when *Extract text* is on. **Download JSON** always exports pixel coordinates.

## Data and the AI log

Everything is kept in `data/` (or `STAMP_DATA_DIR`):

```text
data/
├── history.db                 SQLite: runs, pages, ai_calls
├── uploads/<run>/001_name.pdf the files you uploaded
└── images/<run>/page_<n>.png  the rendered pages shown in the viewer
```

The `ai_calls` table keeps **one row per model call**: the step, model, settings, system and user prompt, the **complete response**, why it stopped, any error and the time taken. Read it with the **AI log** button, `GET /api/runs/{id}/ai_calls`, or directly:

```bash
sqlite3 data/history.db "SELECT page_no, step, finish_reason, response FROM ai_calls WHERE run_id = 1 ORDER BY id;"
```

Images sent to the models are not stored in the log (only their size). Deleting a run deletes its files and rows.

## API

A summary; the full reference with examples is in **[docs/api.md](docs/api.md)**. Interactive docs are served at `/docs` while the app runs.

| Method and path                 | Purpose                                                    |
| ------------------------------- | ---------------------------------------------------------- |
| `POST /api/runs`              | Start a run from one or more files and the chosen settings |
| `GET /api/runs`               | The latest 100 runs                                        |
| `GET /api/runs/{id}`          | One run with its pages and results                         |
| `GET /api/runs/{id}/ai_calls` | The AI log (optional `?page=N`)                          |
| `POST /api/runs/{id}/cancel`  | Stop a running run                                         |
| `DELETE /api/runs/{id}`       | Delete a run and its files                                 |
| `GET /api/models`             | Ollama models (vision-capable first)                       |
| `GET /api/prompt-defaults`    | The built-in prompts                                       |
| `POST /api/falcon/check`      | Try to load Falcon and report the result                   |

## Project layout

```text
stamp-detector/
├── app/
│   ├── main.py              FastAPI app: routes, static files, page images
│   ├── routes.py            REST API
│   ├── pipeline.py          worker: files -> pages -> detector -> results
│   ├── detectors/
│   │   ├── falcon_gemma.py  option 1: Falcon / Gemma grounding, boxes as returned
│   │   ├── vision_only.py   option 2: the vision model returns the boxes
│   │   ├── falcon.py        Falcon Perception wrapper (lazy PyTorch import)
│   │   └── gemma_grounding.py  Gemma box_2d prompt and parser
│   ├── ollama_client.py     streaming Ollama calls + the AI call log
│   ├── schemas.py           JSON schema, prompt rendering, answer parsing
│   ├── prompts.py           built-in prompts (single source of truth)
│   ├── db.py                SQLite access and migrations
│   ├── config.py            paths, limits, environment variables
│   ├── state.py             cancellation flag shared with the worker
│   └── static/              index.html, style.css, app.js
├── tests/                   pytest suite (+ tests/ui for the browser-side tests)
├── docs/                    architecture.md, api.md
├── requirements.txt         runtime dependencies
├── requirements-falcon.txt  optional Falcon dependencies
├── requirements-dev.txt     runtime + test dependencies
└── pyproject.toml           project metadata and pytest settings
```

## Development and tests

```bash
pip install -r requirements-dev.txt
python -m pytest                      # backend: API, workers, parsing, DB migration
```

The tests need **no Ollama, GPU or Falcon**: model calls are replaced by fakes (see `tests/conftest.py`), and each test run uses a throw-away data folder.

Optional browser-side tests (jsdom):

```bash
cd tests/ui
npm install
npm test
```

GitHub Actions runs both on every push (`.github/workflows/tests.yml`).

**Adding a new detector** is a small change: write a function with the signature `run_page(run_id, page, run, image_path) -> (result, log, error)`, register it in `DETECTORS` in `app/pipeline.py`, accept its name in `routes.MODES` and add an option to the UI. See [docs/architecture.md](docs/architecture.md#adding-a-detector).

## Troubleshooting

| Problem                                                  | Fix                                                                                                                                                                                    |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| *Cannot reach Ollama* / empty model list               | Start Ollama (`ollama serve` or the desktop app); set `OLLAMA_URL` if it runs elsewhere                                                                                            |
| A model is missing from the list                         | `ollama pull <name>`; vision-capable models are listed first                                                                                                                         |
| *Falcon is not available*                              | Press **Check Falcon**. Usually PyTorch with CUDA or `requirements-falcon.txt` is not installed, or there is no NVIDIA GPU. Use *Auto* or *Gemma grounding only* meanwhile |
| Gemma grounding returns no boxes with a non-Gemma model  | That backend asks for Gemma's `box_2d` format. Use **Vision model only** for Qwen and other families                                                                           |
| Boxes look shifted or stretched in *Vision model only* | The coordinate system does not match the model. Qwen3-VL and Gemma: *0-1000*. Models that answer in pixels: *Absolute pixels*                                                      |
| Slow first page                                          | The model is loading into memory; later pages are faster (Ollama keeps it loaded for 10 minutes)                                                                                       |
| A page shows an error                                    | Open *Raw model response* under the page image and the **AI log**; they contain the model's exact answer                                                                       |
| Run stuck after a restart                                | Runs interrupted by a restart are marked as errors automatically when the app starts again                                                                                             |

## Limitations

- Accuracy depends on the model. Language models can place boxes imprecisely, especially around small stamps; compare models on your own documents before relying on one.
- In *Falcon + Gemma* the boxes are not corrected in any way; that is by design, so you see the detector's real output.
- Falcon masks are not used or displayed.
- There is no authentication and no multi-user separation; it is a local tool.
- Runs are processed in the app process; a restart interrupts a running run.
- The History list shows the latest 100 runs.

## Credits and licenses

- The Falcon + Gemma idea and the Falcon loading code come from [PromtEngineer/Gemma4-Visual-Agent](https://github.com/PromtEngineer/Gemma4-Visual-Agent).
- [Falcon Perception](https://huggingface.co/tiiuae/Falcon-Perception) by the Technology Innovation Institute, [Ollama](https://ollama.com), [FastAPI](https://fastapi.tiangolo.com), [PyMuPDF](https://pymupdf.readthedocs.io) and [Pillow](https://python-pillow.org).

This project is released under the [MIT License](LICENSE). **The models are not included and have their own licenses** (Falcon Perception, Gemma, Qwen and others); check them before using the models commercially. Note that PyMuPDF is dual-licensed (AGPL / commercial), which matters if you redistribute this app as a service.
