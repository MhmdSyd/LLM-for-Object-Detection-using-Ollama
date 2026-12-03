"""Gemma grounding: ask a Gemma vision model (through Ollama) for boxes in its native `box_2d` format.

Gemma answers `[y_min, x_min, y_max, x_max]` normalised to 0-1000 (note: y first). Other model
families use other formats (Qwen3-VL answers `[x1, y1, x2, y2]` as `bbox_2d`), so for those use
the "Vision model only" option instead.
"""
import json
import re

from ..ollama_client import call_ollama, set_step
from ..prompts import GROUND_PROMPT


def parse_boxes(text):
    """Gemma answer -> [[y_min, x_min, y_max, x_max], ...] normalised 0-1000 (tolerates ```json fences,
    extra prose and truncated output)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text or "", re.DOTALL)
    blob = m.group(1) if m else (text or "")
    data = None
    try:
        data = json.loads(blob)
    except Exception:  # noqa: BLE001
        m2 = re.search(r"\[.*\]", blob, re.DOTALL)
        if m2:
            try:
                data = json.loads(m2.group())
            except Exception:  # noqa: BLE001
                data = None
    if data is None:  # salvage individual objects from truncated output
        data = []
        for om in re.finditer(r"\{[^{}]*\}", blob):
            try:
                data.append(json.loads(om.group()))
            except Exception:  # noqa: BLE001
                pass
    if isinstance(data, dict):
        data = data.get("boxes") or data.get("objects") or [data]
    out = []
    for it in data if isinstance(data, list) else []:
        box = it.get("box_2d") if isinstance(it, dict) else None
        if isinstance(box, list) and len(box) == 4:
            try:
                out.append([float(v) for v in box])
            except Exception:  # noqa: BLE001
                pass
    return out


def ground_prompt_for(run, query):
    """The user's (edited) grounding prompt for this run, with {q} replaced by the query."""
    template = ((run.get("extra") or {}).get("ground_prompt") or "").strip() or GROUND_PROMPT
    prompt = template.replace("{q}", query)
    if "{q}" not in template:  # the user's prompt has no placeholder: still tell the model what to find
        prompt += f'\nObject to find: "{query}"'
    return prompt


def detect_gemma(run_id, page, run, img_path, query, get_log):
    """One grounding call -> [{'bbox': [x1, y1, x2, y2]}] in page pixels (only the 0-1000 -> pixel conversion)."""
    width, height = page["width"], page["height"]
    set_step(f"gemma grounding '{query}'")
    raw, _ = call_ollama(run_id, page["id"], run, ground_prompt_for(run, query), img_path, 0.0, 1.0, False,
                         num_predict=1500, raw_prefix=get_log())
    dets = []
    for y1, x1, y2, x2 in parse_boxes(raw):
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        bbox = [max(0, int(x1 / 1000 * width)), max(0, int(y1 / 1000 * height)),
                min(width, int(x2 / 1000 * width)), min(height, int(y2 / 1000 * height))]
        if bbox[2] - bbox[0] >= 3 and bbox[3] - bbox[1] >= 3:
            dets.append({"bbox": bbox})
    return dets
