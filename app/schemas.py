"""JSON schema, prompt rendering and answer parsing for the vision model. Pure functions.

The model answers in one of two wire formats (flat, so small models follow them reliably):
  stamp   {"has_stamp": bool,  "stamps":  [{"x1","y1","x2","y2" (, "text")}]}
  general {"has_object": bool, "objects": [{"x1","y1","x2","y2","label"}]}
and `normalize_result` turns either into the one format that is stored (see docs/api.md).
"""
import json
import re

from .config import MAX_DETECTIONS

WIRE = {"stamp": ("has_stamp", "stamps"), "general": ("has_object", "objects")}  # (flag key, list key)

COORD_HINTS = {
    "pixels": "absolute pixels of this image (origin top-left)",
    "norm1000": "coordinates normalized to a 0-1000 scale (origin top-left)",
    "norm1": "relative coordinates between 0 and 1 (origin top-left)",
}


def build_schema(mode: str, extract_text: bool, coord_mode: str) -> dict:
    """One small object per detection. Coordinates come first so that a truncated answer still
    contains usable boxes. maxItems / maxLength stop endless lists and endless strings."""
    num = {"type": "number"} if coord_mode == "norm1" else {"type": "integer"}
    props = {k: num for k in ("x1", "y1", "x2", "y2")}
    required = ["x1", "y1", "x2", "y2"]
    if mode == "general":
        props["label"] = {"type": "string", "maxLength": 80}
        required.append("label")
    elif extract_text:
        props["text"] = {"type": "string", "maxLength": 120}
        required.append("text")
    flag, key = WIRE[mode]
    item = {"type": "object", "properties": props, "required": required}
    return {
        "type": "object",
        "properties": {flag: {"type": "boolean"}, key: {"type": "array", "items": item, "maxItems": MAX_DETECTIONS[mode]}},
        "required": [flag, key],
    }


def render_prompt(template: str, w: int, h: int, coord_mode: str, mode: str, extract_text: bool, query: str) -> str:
    """Fill the placeholders and append the fixed output-format footer, so an edited prompt can't break the JSON contract."""
    text = (
        template.replace("{width}", str(w))
        .replace("{height}", str(h))
        .replace("{coord_hint}", COORD_HINTS.get(coord_mode, COORD_HINTS["pixels"]))
    )
    limit = MAX_DETECTIONS[mode]
    if mode == "general":
        if "{query}" in text:
            text = text.replace("{query}", query)
        else:  # the user's prompt has no placeholder: still say what to find
            text += f"\nFind: {query}"
        text = text.replace("{text_instruction}", "")
        fmt = '{"has_object": true, "objects": [{"x1": 0, "y1": 0, "x2": 0, "y2": 0, "label": ""}]}'
        what, empty = "object", '{"has_object": false, "objects": []}'
    else:
        text = text.replace(
            "{text_instruction}",
            "For every stamp also read the text printed inside it and put it in the text field."
            if extract_text else "Do not extract any text.",
        )
        fmt = ('{"has_stamp": true, "stamps": [{"x1": 0, "y1": 0, "x2": 0, "y2": 0'
               + (', "text": ""' if extract_text else "") + "}]}")
        what, empty = "stamp", '{"has_stamp": false, "stamps": []}'
    return (
        text
        + "\n\nReply with compact JSON only, in exactly this shape: " + fmt
        + f"\n(x1,y1) = top-left corner, (x2,y2) = bottom-right corner. List every {what} ONCE, at most {limit}. "
        + f"If there is no {what} reply {empty}."
    )


def _n(v):
    f = float(v)
    return int(f) if f.is_integer() else round(f, 4)


def _box(s):
    """detection object {x1,y1,x2,y2} -> [[x1,y1],[x2,y2]] or None"""
    try:
        return [[_n(s["x1"]), _n(s["y1"])], [_n(s["x2"]), _n(s["y2"])]]
    except (KeyError, TypeError, ValueError):
        return None


def normalize_result(page_no: int, parsed: dict, mode: str, extract_text: bool) -> dict:
    """Model answer -> the stored result:
    {"page", "mode", "has_object", "detections": [{"label", "box": [[x1,y1],[x2,y2]], ("text")}]}
    Unreadable boxes, zero-area boxes and repeated boxes are dropped."""
    flag, key = WIRE[mode]
    items = parsed.get(key)
    dets, seen = [], set()
    for s in items if isinstance(items, list) else []:
        b = _box(s)
        if not b or b[0][0] == b[1][0] or b[0][1] == b[1][1]:
            continue  # unreadable or zero-area box
        k = json.dumps(b)
        if k in seen:
            continue  # model repeated the same box
        seen.add(k)
        if mode == "general":
            d = {"label": str(s.get("label") or "object").strip()[:80] or "object", "box": b}
        else:
            d = {"label": "stamp", "box": b}
            if extract_text:
                d["text"] = str(s.get("text", ""))
        dets.append(d)
    return {"page": page_no, "mode": mode, "has_object": bool(dets), "detections": dets}


def salvage(raw: str, mode: str):
    """Recover every COMPLETE detection object from a truncated or looping answer."""
    items = []
    for m in re.finditer(r"\{[^{}]*\}", raw or ""):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and all(k in d for k in ("x1", "y1", "x2", "y2")):
            items.append(d)
    flag, key = WIRE[mode]
    return {flag: True, key: items} if items else None
