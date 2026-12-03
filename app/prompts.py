"""Built-in prompts. The UI loads them from GET /api/prompt-defaults, so this is the only copy.

A run stores the prompts it was started with, so editing them in the UI never affects old runs.
"""

# System message sent with every call to a vision model.
DEFAULT_SYSTEM = """You are a precise document-analysis assistant. You inspect one page image at a time and detect official stamps: circular, round, oval, rectangular, square, triangular, diamond, hexagonal, or irregular/decorative outlines ink stamps. Handwritten signatures and printed logos are NOT stamps. Answer with valid JSON only."""

# "Vision model only" mode. Placeholders: {width} {height} {coord_hint} {text_instruction}
DEFAULT_AGENT = """Look at this page image (width={width}px, height={height}px).
Decide whether the page contains one or more stamps.
If yes, return a bounding box for every stamp (x1,y1 = top-left corner, x2,y2 = bottom-right corner) in {coord_hint}. List each stamp only once.
{text_instruction}
If there is no stamp: has_stamp=false and empty lists."""

# "Falcon + Gemma" mode, Gemma grounding backend. Placeholder: {q} (the detector query).
GROUND_PROMPT = """Detect every instance of: "{q}".
Return ONLY a JSON list inside a ```json block. Each item must be {"box_2d": [y_min, x_min, y_max, x_max], "label": "<short name>"} with coordinates normalized to 0-1000. Give each instance its own tight box. If nothing matches, return []. Limit to 40 items."""

DEFAULT_FALCON_QUERY = "stamp"

PROMPT_DEFAULTS = {
    "system": DEFAULT_SYSTEM,
    "agent": DEFAULT_AGENT,
    "ground": GROUND_PROMPT,
    "falcon_query": DEFAULT_FALCON_QUERY,
}
