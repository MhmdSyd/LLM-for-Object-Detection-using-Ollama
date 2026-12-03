# Stamp Detector: project notes

FastAPI + Ollama (vision) + SQLite + a single-page UI. No OpenCV, no NumPy.

## What it does
Upload one or more **PDF, JPG or PNG** files. Everything uploaded together is **one run**: every PDF page and every image is one page of the run. For each page the app finds stamps and draws them on the page image. Every run is kept in the History card and can be reopened, compared, downloaded and re-run with the same settings.

## The two detection options
| Option | How it works | Ollama calls per page |
|---|---|---|
| **Falcon + Gemma** (default) | A detector finds the stamps from a text query and its boxes are shown **exactly as returned** (no measuring, trimming, re-checking or merging). Backend: *Auto* (Falcon if it can load on an NVIDIA GPU, otherwise Gemma grounding), *Falcon only* (error if it cannot run) or *Gemma grounding only* (Gemma 4 `box_2d`, 0-1000, converted to pixels). | Falcon: 0. Gemma grounding: 1 per query |
| **Vision model only** | The Ollama vision model returns the boxes (and optionally the text) itself, with a JSON schema, retries and recovery of partial answers. | 1 (up to 3 attempts) |

Settings of **Falcon + Gemma**: Detector backend, **Check Falcon** button (tries to load Falcon and says why it cannot run), Detector query (comma-separated list allowed, e.g. `stamp, seal`, every returned box is shown), Gemma grounding prompt (`{q}` = query).
Settings of **Vision model only**: Agent prompt (`{width} {height} {coord_hint} {text_instruction}`), Coordinate system (0-1000 / pixels / 0-1), Extract text.
Shared: Vision model, System prompt (sent with every Gemma / vision-model call; Falcon only receives the query), Temperature, PDF render DPI, Max tokens, Timeout per page.

## Uploads
- Accepted: `.pdf`, `.jpg`, `.jpeg`, `.png`, any number, in one request. Pages are numbered in upload order (PDF pages first-to-last, then the next file).
- Images: phone-photo rotation (EXIF) is applied, transparent PNGs get a white background, photos larger than 4096 px are scaled down. PDFs are rendered at the chosen DPI.
- Each page remembers its source (`contract.pdf p.2`, `scan1.jpg`), shown above the page image.
- Any unsupported file rejects the whole upload (nothing is created); an unreadable file stops the run with an error naming the file.

## UI
History card is limited to 700 px and its list scrolls (the "History" header stays on top). **Compare with** overlays another run of the same files in orange on the current page (counts and matched boxes shown). **Reuse settings** reloads a run's settings (old runs made with removed modes fall back to Falcon + Gemma). **Download JSON**, **AI log**, **Stop**, delete.

## Result format (per page)
```json
{ "page": 1, "has_stamp": true, "method": "falcon",
  "detector": {"backend": "falcon", "queries": ["stamp"], "detections": 1},
  "stamp_location": [[[x1,y1],[x2,y2]]],
  "stamp_polygon":  [[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]],
  "stamp_query": ["stamp"], "stamp_backend": ["falcon"] }
```
Pixels of the page image. *Vision model only* returns `stamp_location` in the chosen coordinate system (+ `stamp_text`).

## Data
`data/history.db` (SQLite): `runs`, `pages` (with `source`), `ai_calls` (every prompt and complete response: step, model, prompts, response, finish reason, error, seconds). `data/images/<run>/page_<n>.png`, `data/uploads/<run>/<nnn>_<name>`. Read the AI log with the button, `GET /api/runs/{id}/ai_calls`, or `sqlite3 data/history.db "SELECT page_no, step, response FROM ai_calls WHERE run_id=12"`. Databases from older versions open as they are (old columns stay, unused).

## API
`POST /api/runs` (multipart: `files` x N, model, system_prompt, agent_prompt, temperature, extract_text, dpi, coord_mode, max_tokens, page_timeout, mode=`falcon`|`llm`, extra_json) · `GET /api/runs` · `GET /api/runs/{id}` · `GET /api/runs/{id}/ai_calls` · `POST /api/runs/{id}/cancel` · `DELETE /api/runs/{id}` · `GET /api/models` · `GET /api/prompt-defaults` · `POST /api/falcon/check`

## Run
```
pip install -r requirements.txt
uvicorn main:app --port 8080       # http://127.0.0.1:8080
```
Ollama must be running with a vision model (for example `ollama pull gemma4:12b`). Falcon is optional (see the comments in `requirements.txt`); it runs through PyTorch on an NVIDIA GPU, not through Ollama. Set `OLLAMA_URL` if Ollama is not on `127.0.0.1:11434`.

## Removed in this version
All OpenCV-based options: Locate, Tiles, Grid, Colour modes and their settings (zoom, outline fit, ink contrast, colour sensitivity, outline trim, grid size, AI outline check, crop verification, their prompts), and `opencv-python-headless` / NumPy from the requirements. Old runs made with them still open in the History.

## Limits
- Falcon masks are not used or shown (boxes only). Gemma grounding boxes are only as accurate as the model.
- Falcon runs one job at a time (lock); a Falcon error on a page falls back to Gemma in *Auto* mode and the reason is written in the page log.
- The History card is limited to the latest 100 runs.

## Tested (simulated Gemma / Falcon; no GPU or Ollama here)
Boxes returned unchanged; OpenCV never imported; PDF + 3 images in one run (order, sources, EXIF rotation, transparent PNG, 4096 px cap); Gemma grounding conversion; Auto fallback, forced-Falcon error, several queries, nothing detected; Vision model only; validation (txt, mixed batch, removed modes, unreadable image); delete cleans files; old database and old runs open; UI: two modes only, no leftover controls, multi-file request, history card max-height 700 px with scrolling list, Download JSON and AI log.
**Not tested:** real Falcon, real Ollama models.
