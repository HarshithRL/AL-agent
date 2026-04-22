"""Analyst subagent — plan -> genie_query -> visualize -> summarize -> reason.

Specialized subagent for Ashok Leyland business-metrics Q&A. Uses a
Databricks Genie Space as its data tool, turns each returned table into
Highcharts configs via rule-based selection, summarizes large tables into
pandas describe/head/tail, then reasons over the results to produce
written business commentary.
"""

import logging
from typing import Optional

import mlflow
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from core.charts import pick_charts
from core.config import get_genie_service, get_llm, settings
from core.state import AgentState
from core.tables import summarize_table

logger = logging.getLogger(__name__)

ANALYST_SYSTEM = (
    "You are an analyst for Ashok Leyland (Indian commercial vehicle OEM — "
    "MHCV, LCV, buses, defense, aftermarket). You answer business-metrics "
    "questions by (1) deciding what data to fetch from the company's Genie "
    "Space, (2) reading the results, and (3) producing clear, number-backed "
    "commentary for ops and leadership. Keep derivations explicit (YoY %, "
    "MoM %, share vs. segment). Flag data gaps instead of guessing."
)


@mlflow.trace(name="subagent.plan")
def plan_node(state: AgentState) -> dict:
    """Produce one broad Genie query (at most two) to retrieve all needed data."""
    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                ANALYST_SYSTEM
                + "\n\nProduce ONE broad natural-language query for the Genie "
                "Space that retrieves ALL rows and columns needed to answer "
                "the user — include the grouping dimension (month, segment, "
                "dealer, etc.) and every comparison period in the same query "
                "so Genie returns a multi-row, multi-column table. Prefer one "
                "wide query over several narrow slice-by-slice ones — narrow "
                "queries often get answered as prose without a SQL result, "
                "which cannot be tabulated or charted. Emit a second query "
                "only if the user genuinely asks about two unrelated topics. "
                "One query per line, no numbering or commentary."
            )
        ),
        HumanMessage(content=state.get("user_query", "")),
    ]
    raw = llm.invoke(prompt).content
    text = raw if isinstance(raw, str) else str(raw)
    user_query = state.get("user_query", "")
    queries = [q.strip("-•* ").strip() for q in text.splitlines() if q.strip()][:2]
    return {"plan_queries": queries or [user_query]}


def _df_to_table(gr) -> dict | None:
    """Convert a GenieResult's DataFrame to {"columns": [...], "rows": [...]}.

    Keeps the downstream shape unchanged so `visualize_node`, `synthesize_node`,
    and `charts.pick_charts` don't need to learn about DataFrames. The typed
    column info (name, Genie-reported SQL type) rides along on `df.attrs`.
    """
    df = getattr(gr, "df", None)
    if df is None or df.empty:
        return None
    col_info = df.attrs.get("column_types") or [(c, "STRING") for c in df.columns]
    columns = [{"name": name, "type": (t or "string").lower()} for name, t in col_info]
    rows = df.where(df.notna(), None).values.tolist()
    return {"columns": columns, "rows": rows}


@mlflow.trace(name="subagent.genie_query")
def genie_query_node(state: AgentState) -> dict:
    """Call the Genie Space via `GenieService.ask` per planned query.

    One failure doesn't kill the batch — each result captures either the
    structured table + SQL + NL text, or an `error` string for that query.
    """
    genie = get_genie_service()
    space_id = settings.GENIE_SPACE_ID
    results: list[dict] = []
    for q in state.get("plan_queries", []):
        with mlflow.start_span(name="genie.invoke") as span:
            span.set_attributes({"query": q[:250]})
            try:
                gr = genie.ask(q, space_id=space_id)
                table = _df_to_table(gr)
                # Prefer SQL description as the narrative (Genie's NL commentary
                # often restates the result); fall back to `text` then `feedback`.
                answer = gr.description or gr.text or gr.feedback or ""
                err_str = gr.error if gr.status in ("FAILED", "TIMEOUT") else None
                span.set_attributes({
                    "status": gr.status,
                    "has_table": table is not None,
                    "n_rows": gr.row_count,
                    "total_rows": gr.total_row_count,
                    "truncated": gr.is_truncated,
                    "has_sql": bool(gr.sql),
                    "answer_chars": len(answer or ""),
                    "error_type": "none" if not err_str else "genie",
                })
                logger.info(
                    "genie_query: q=%r status=%s n_rows=%d has_table=%s has_sql=%s",
                    q[:120], gr.status, gr.row_count, table is not None, bool(gr.sql),
                )
                results.append({
                    "query": q,
                    "answer": answer,
                    "table": table,
                    "sql": gr.sql,
                    "description": gr.description,
                    "status": gr.status,
                    "row_count": gr.row_count,
                    "total_row_count": gr.total_row_count,
                    "is_truncated": gr.is_truncated,
                    "conversation_id": gr.conversation_id,
                    "message_id": gr.message_id,
                    "error": err_str,
                })
            except Exception as exc:
                logger.exception("Genie ask failed for query: %s", q)
                span.set_attributes(
                    {"status": "error", "error_type": type(exc).__name__}
                )
                results.append({
                    "query": q,
                    "answer": "",
                    "table": None,
                    "sql": None,
                    "description": None,
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                })
    return {"genie_results": results}


@mlflow.trace(name="subagent.visualize")
def visualize_node(state: AgentState) -> dict:
    """Turn each Genie table into 0-N Highcharts configs via rules."""
    charts: list[list[dict]] = []
    genie_results = state.get("genie_results", []) or []
    logger.info("visualize_node: INPUT n_genie_results=%d", len(genie_results))
    for i, r in enumerate(genie_results):
        table = r.get("table")
        if not table:
            logger.info(
                "visualize_node: result[%d] NO table (answer_chars=%d error=%r) -> []",
                i, len(r.get("answer") or ""), r.get("error"),
            )
            charts.append([])
            continue
        if not table.get("rows"):
            logger.info(
                "visualize_node: result[%d] table has 0 rows (cols=%d) -> []",
                i, len(table.get("columns") or []),
            )
            charts.append([])
            continue
        logger.info(
            "visualize_node: result[%d] calling pick_charts n_rows=%d n_cols=%d query=%r",
            i, len(table["rows"]), len(table["columns"]), (r.get("query") or "")[:120],
        )
        with mlflow.start_span(name="visualize.pick") as span:
            picks = pick_charts(table["columns"], table["rows"], title=r["query"])
            span.set_attributes({
                "n_rows": len(table["rows"]),
                "n_cols": len(table["columns"]),
                "n_charts": len(picks),
                "types": ",".join(p["chart"].get("type", "mixed") for p in picks) or "none",
            })
        logger.info("visualize_node: result[%d] pick_charts returned %d charts",
                    i, len(picks))
        charts.append(picks)
    logger.info(
        "visualize_node: OUTPUT charts_per_query=%s total_charts=%d",
        [len(c) for c in charts], sum(len(c) for c in charts),
    )
    return {"charts": charts}


@mlflow.trace(name="subagent.summarize")
def summarize_node(state: AgentState) -> dict:
    """Per-table pandas summary feeding reason_node.

    <=25 rows: full df.to_string() rendering.
    >25 rows: describe + head(5) + tail(5). Keeps the reason prompt bounded
    while the raw table still streams to the UI unchanged.
    """
    summaries: list[Optional[dict]] = []
    genie_results = state.get("genie_results", []) or []
    for r in genie_results:
        with mlflow.start_span(name="summarize.build") as span:
            s = summarize_table(r.get("table"))
            if s is None:
                span.set_attributes({"has_table": False, "mode": "none"})
            else:
                span.set_attributes({
                    "has_table": True,
                    "mode": s["mode"],
                    "n_rows": s["n_rows"],
                    "n_cols": s["n_cols"],
                })
        summaries.append(s)
    logger.info(
        "summarize_node: modes=%s",
        [s["mode"] if s else "none" for s in summaries],
    )
    return {"table_summaries": summaries}


def _format_for_reason(r: dict, s: Optional[dict]) -> str:
    if r.get("error"):
        return f"Q: {r['query']}\nGenie error: {r['error']}"
    parts = [f"Q: {r['query']}", f"Genie answer:\n{r.get('answer', '')}"]
    if s and s["mode"] == "raw":
        parts.append(
            f"Full result ({s['n_rows']} rows x {s['n_cols']} cols):\n{s['rendered']}"
        )
    elif s and s["mode"] == "summary":
        parts.append(
            f"Result too large for raw inclusion ({s['n_rows']} rows x "
            f"{s['n_cols']} cols). Pandas summary follows.\n"
            f"describe:\n{s['describe']}\n\n"
            f"head(5):\n{s['head']}\n\n"
            f"tail(5):\n{s['tail']}"
        )
    return "\n\n".join(parts)


@mlflow.trace(name="subagent.reason")
def reason_node(state: AgentState) -> dict:
    """Interpret Genie results, compute derivations, write business analysis."""
    llm = get_llm(temperature=0.2)

    genie_results = state.get("genie_results", []) or []
    summaries = state.get("table_summaries") or [None] * len(genie_results)
    context = "\n\n---\n\n".join(
        _format_for_reason(r, s) for r, s in zip(genie_results, summaries)
    )
    prompt = [
        SystemMessage(
            content=(
                ANALYST_SYSTEM
                + "\n\nUse ONLY the Genie results below. Compute YoY/MoM/"
                "share explicitly when relevant. If a number is missing, "
                "say so rather than inventing it. When a Pandas summary "
                "(describe/head/tail) is provided instead of raw rows, "
                "reason from those stats rather than fabricating row-level "
                "figures."
            )
        ),
        HumanMessage(
            content=f"User question:\n{state.get('user_query', '')}\n\nGenie data:\n{context}"
        ),
    ]
    analysis = llm.invoke(prompt).content
    return {
        "analysis_text": analysis,
        "subagent_output": {
            "answer": analysis,
            "queries": state.get("plan_queries", []),
            "tables": [r.get("table") for r in genie_results],
            "charts": state.get("charts", []),
        },
    }


def build_subagent():
    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node("genie_query", genie_query_node)
    g.add_node("visualize", visualize_node)
    g.add_node("summarize", summarize_node)
    g.add_node("reason", reason_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "genie_query")
    g.add_edge("genie_query", "visualize")
    g.add_edge("visualize", "summarize")
    g.add_edge("summarize", "reason")
    g.add_edge("reason", END)
    return g.compile()
