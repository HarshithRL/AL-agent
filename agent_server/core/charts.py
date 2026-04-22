"""LLM-driven Highcharts picker for Genie-returned tables.

`pick_charts` sends only the table schema + a small row sample + row count
to a lightweight LLM (default `databricks-gpt-5-nano`, configurable via
`CHART_LLM_ENDPOINT_NAME`). The LLM returns a JSON list of chart specs
referring to columns by name; Python then assembles Highcharts configs
from the FULL row set — the LLM never sees the complete table.
"""

import json
import logging
import re
from datetime import date, datetime

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import get_chart_llm

logger = logging.getLogger(__name__)

SAMPLE_ROWS = 5
SAMPLE_VALUE_MAX_CHARS = 50
MAX_CHARTS_PER_TABLE = 2
SUPPORTED_TYPES = {"line", "column", "bar", "area", "spline", "pie", "scatter"}

CHART_SYSTEM = (
    "You choose Highcharts visualizations for a SQL result table. You see "
    "the schema (column name + type), total row count, and a small sample "
    "of rows — NOT the full data. Decide the best 0-2 charts for the WHOLE "
    "table (not just the sample) and reply with JSON ONLY, no prose or "
    "code fences, matching this schema:\n"
    "{\n"
    '  "charts": [\n'
    '    {"type": "line|column|bar|area|spline", "title": "string", '
    '"x_column": "col", "y_columns": ["col", ...]},\n'
    '    {"type": "pie", "title": "string", "label_column": "col", '
    '"value_column": "col"},\n'
    '    {"type": "scatter", "title": "string", "x_column": "col", '
    '"y_columns": ["col"]}\n'
    "  ]\n"
    "}\n"
    "Guidance:\n"
    "- line/spline/area for time-series (date/period on x).\n"
    "- column for <=12 categories, bar for more.\n"
    "- pie only when rows sum to a whole (share/percent).\n"
    "- scatter for two numerics with no date/category.\n"
    "- Return {\"charts\": []} when nothing would be meaningful.\n"
    "- NEVER invent column names — copy them verbatim from the schema."
)


def _fmt(v):
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v


def _schema(columns: list) -> str:
    return "\n".join(
        f"- {c['name']} ({c.get('type', 'string')})" for c in columns
    )


def _sample(columns: list, rows: list) -> str:
    header = " | ".join(c["name"] for c in columns)
    lines = [header, "-" * len(header)]
    for r in rows[:SAMPLE_ROWS]:
        cells = []
        for v in r:
            s = "" if v is None else str(_fmt(v))
            if len(s) > SAMPLE_VALUE_MAX_CHARS:
                s = s[: SAMPLE_VALUE_MAX_CHARS - 1] + "…"
            cells.append(s)
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def _parse_specs(content: str) -> list[dict]:
    m = re.search(r"\{[\s\S]*\}", content)
    if not m:
        logger.info("charts: _parse_specs no JSON object found in LLM content")
        return []
    try:
        payload = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("charts: _parse_specs JSON decode failed: %s | content=%r",
                       exc, content[:500])
        return []
    charts = payload.get("charts") if isinstance(payload, dict) else None
    if not isinstance(charts, list):
        logger.info("charts: _parse_specs payload missing 'charts' list | payload=%r",
                    str(payload)[:300])
        return []
    return charts


def _col_index(columns: list, name: str) -> int | None:
    for i, c in enumerate(columns):
        if c["name"] == name:
            return i
    return None


def _build_xy(spec: dict, columns: list, rows: list) -> dict | None:
    x = spec.get("x_column")
    ys = spec.get("y_columns") or []
    if not x or not isinstance(ys, list) or not ys:
        return None
    x_i = _col_index(columns, x)
    if x_i is None:
        return None
    y_idx = [(y, _col_index(columns, y)) for y in ys]
    y_idx = [(n, i) for n, i in y_idx if i is not None]
    if not y_idx:
        return None
    return {
        "chart": {"type": spec.get("type")},
        "title": {"text": spec.get("title") or ""},
        "xAxis": {
            "categories": [_fmt(r[x_i]) for r in rows],
            "title": {"text": x},
        },
        "yAxis": {"title": {"text": "Value"}},
        "series": [
            {"name": name, "data": [r[i] for r in rows]}
            for name, i in y_idx
        ],
    }


def _build_pie(spec: dict, columns: list, rows: list) -> dict | None:
    lbl = spec.get("label_column")
    val = spec.get("value_column")
    if not lbl or not val:
        return None
    li = _col_index(columns, lbl)
    vi = _col_index(columns, val)
    if li is None or vi is None:
        return None
    return {
        "chart": {"type": "pie"},
        "title": {"text": spec.get("title") or ""},
        "series": [{
            "name": val,
            "data": [{"name": r[li], "y": r[vi]} for r in rows],
        }],
    }


def _build_scatter(spec: dict, columns: list, rows: list) -> dict | None:
    x = spec.get("x_column")
    ys = spec.get("y_columns") or []
    if not x or not ys:
        return None
    x_i = _col_index(columns, x)
    y_i = _col_index(columns, ys[0])
    if x_i is None or y_i is None:
        return None
    return {
        "chart": {"type": "scatter"},
        "title": {"text": spec.get("title") or ""},
        "xAxis": {"title": {"text": x}},
        "yAxis": {"title": {"text": ys[0]}},
        "series": [{
            "name": "Observations",
            "data": [[r[x_i], r[y_i]] for r in rows],
        }],
    }


def _build(spec: dict, columns: list, rows: list) -> dict | None:
    t = spec.get("type")
    if t not in SUPPORTED_TYPES:
        return None
    if t == "pie":
        return _build_pie(spec, columns, rows)
    if t == "scatter":
        return _build_scatter(spec, columns, rows)
    return _build_xy(spec, columns, rows)


def pick_charts(columns: list, rows: list, title: str = "") -> list[dict]:
    """LLM-picked Highcharts configs for a Genie table.

    Returns [] for empty/degenerate inputs or when the LLM decides no chart
    is meaningful. The LLM receives only schema + row count + a 5-row
    sample; the returned charts' series are filled from the full `rows`.
    """
    n_rows = len(rows) if rows else 0
    n_cols = len(columns) if columns else 0
    col_names = [c.get("name") for c in columns] if columns else []
    logger.info(
        "charts: pick_charts INPUT title=%r n_rows=%d n_cols=%d cols=%r",
        title[:120], n_rows, n_cols, col_names,
    )

    if not rows or n_rows < 2 or n_cols < 2:
        logger.info(
            "charts: pick_charts EARLY-RETURN [] reason=degenerate n_rows=%d n_cols=%d",
            n_rows, n_cols,
        )
        return []

    user_msg = (
        f"Query/title: {title or '(none)'}\n\n"
        f"Columns (n={n_cols}):\n{_schema(columns)}\n\n"
        f"Total rows: {n_rows}\n\n"
        f"Sample (first {min(SAMPLE_ROWS, n_rows)} rows):\n"
        f"{_sample(columns, rows)}"
    )
    try:
        response = get_chart_llm().invoke([
            SystemMessage(content=CHART_SYSTEM),
            HumanMessage(content=user_msg),
        ])
    except Exception as exc:
        logger.exception("charts: pick_charts LLM invoke failed: %s", exc)
        return []

    raw = response.content
    text = raw if isinstance(raw, str) else str(raw)
    logger.info("charts: pick_charts LLM RAW (first 800 chars)=%r", text[:800])

    specs = _parse_specs(text)
    logger.info("charts: pick_charts parsed %d specs: %r", len(specs), specs[:4])

    charts: list[dict] = []
    for i, spec in enumerate(specs[:MAX_CHARTS_PER_TABLE]):
        if not isinstance(spec, dict):
            logger.info("charts: spec[%d] skipped — not a dict (type=%s)",
                        i, type(spec).__name__)
            continue
        built = _build(spec, columns, rows)
        if built:
            charts.append(built)
            logger.info("charts: spec[%d] built OK type=%s", i, spec.get("type"))
        else:
            logger.info(
                "charts: spec[%d] _build returned None type=%s x=%r ys=%r "
                "label=%r val=%r",
                i, spec.get("type"), spec.get("x_column"),
                spec.get("y_columns"), spec.get("label_column"),
                spec.get("value_column"),
            )
    logger.info("charts: pick_charts OUTPUT n_charts=%d", len(charts))
    return charts
