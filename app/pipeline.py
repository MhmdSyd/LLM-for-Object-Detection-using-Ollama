"""Background worker: uploaded files -> page images -> detector -> results in the database."""
import json
import time

import pymupdf  # PyMuPDF: renders PDF pages to images (no poppler needed)
from PIL import Image, ImageOps

from .config import IMG_DIR, MAX_IMAGE_SIDE, UPLOAD_DIR
from .db import add_page, db, update_page
from .detectors import falcon_gemma, vision_only
from .state import CANCELLED, Cancelled

DETECTORS = {"falcon": falcon_gemma.run_page, "llm": vision_only.run_page}


def render_sources(run_id, run, sources, out_dir):
    """PDFs and images -> page_<n>.png plus one `pages` row each. Returns the number of pages."""
    n = 0
    for s in sources:
        path, name = UPLOAD_DIR / str(run_id) / s["file"], s["name"]
        try:
            if name.lower().endswith(".pdf"):
                with pymupdf.open(path) as doc:
                    for i, page in enumerate(doc, start=1):
                        n += 1
                        pix = page.get_pixmap(dpi=run["dpi"])
                        pix.save(out_dir / f"page_{n}.png")
                        add_page(run_id, n, pix.width, pix.height, f"{name} p.{i}")
            else:
                im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")  # phone photos: honor rotation
                bg = Image.new("RGB", im.size, (255, 255, 255))                  # transparent PNG -> white, not black
                bg.paste(im, mask=im.getchannel("A"))
                bg.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
                n += 1
                bg.save(out_dir / f"page_{n}.png")
                add_page(run_id, n, bg.width, bg.height, name)
        except Exception as e:
            raise RuntimeError(f"Cannot read '{name}': {e}")
    return n


def count_pages(run_id, sources):
    total = 0
    for s in sources:
        if s["name"].lower().endswith(".pdf"):
            try:
                with pymupdf.open(UPLOAD_DIR / str(run_id) / s["file"]) as d:
                    total += len(d)
            except Exception as e:
                raise RuntimeError(f"Cannot read '{s['name']}': {e}")
        else:
            total += 1
    return total


def process_run(run_id: int):
    with db() as c:
        run = dict(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())
    try:  # detector options / prompt edited in the UI (see routes.create_run)
        run["extra"] = json.loads(run.get("extra_json") or "{}")
    except json.JSONDecodeError:
        run["extra"] = {}
    sources = json.loads(run.get("sources_json") or "[]")
    detect = DETECTORS.get(run.get("mode"), vision_only.run_page)
    out_dir = IMG_DIR / str(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1) files -> page images (every PDF page and every image is one page of this run)
        total = count_pages(run_id, sources)  # first, so the progress bar knows the total
        with db() as c:
            c.execute("UPDATE runs SET total_pages=?, status='running' WHERE id=?", (total, run_id))
        render_sources(run_id, run, sources, out_dir)

        # 2) page by page -> detector
        with db() as c:
            pages = [dict(r) for r in c.execute("SELECT * FROM pages WHERE run_id=? ORDER BY page_no", (run_id,))]
        for p in pages:
            if run_id in CANCELLED:
                raise Cancelled()
            t0 = time.time()
            update_page(p["id"], status="running", raw_response="", error=None)
            result, raw, err = detect(run_id, p, run, out_dir / f"page_{p['page_no']}.png")
            update_page(
                p["id"], status="error" if result is None else "done",
                result_json=json.dumps(result) if result else None,
                raw_response=raw, error=err, seconds=round(time.time() - t0, 2),
            )
        with db() as c:
            c.execute("UPDATE runs SET status='done' WHERE id=?", (run_id,))
    except Cancelled:
        with db() as c:
            c.execute("UPDATE pages SET status='error', error='Stopped by user' "
                      "WHERE run_id=? AND status IN ('pending','running')", (run_id,))
            c.execute("UPDATE runs SET status='cancelled', error='Stopped by user' WHERE id=?", (run_id,))
    except Exception as e:
        with db() as c:
            c.execute("UPDATE runs SET status='error', error=? WHERE id=?", (str(e), run_id))
    finally:
        CANCELLED.discard(run_id)
