"""Supervisor graph — classify -> (analyst_subagent | greeting) -> synthesize."""

import logging

import mlflow
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from core.config import get_llm
from core.state import AgentState
from core.subagent import build_subagent

logger = logging.getLogger(__name__)

CLASSIFIER_SYSTEM = (
    "Classify the user's intent. Reply ONLY with one word: "
    "'analyst' if it's a question about Ashok Leyland business metrics "
    "(sales, production, inventory, defects, market share, dealer "
    "performance, aftermarket, service, or similar), "
    "'smalltalk' for greetings or off-topic messages."
)


@mlflow.trace(name="classify")
def classify_node(state: AgentState) -> dict:
    llm = get_llm()
    out = (
        llm.invoke(
            [
                SystemMessage(content=CLASSIFIER_SYSTEM),
                HumanMessage(content=state["user_query"]),
            ]
        )
        .content.strip()
        .lower()
    )
    intent = "analyst" if "analyst" in out else "smalltalk"
    return {"intent": intent}


def route(state: AgentState) -> str:
    return state["intent"]


@mlflow.trace(name="synthesize")
def synthesize_node(state: AgentState) -> dict:
    """Pick the final response_text and assemble structured output_items.

    output_items is an ordered list of {type, content} dicts where type is
    one of "text", "table", or "visualization". Order is: analysis text
    first, then per Genie query: its table (if any), then its charts.
    """
    text = state.get("analysis_text") or (state.get("subagent_output") or {}).get(
        "answer", ""
    )

    items: list[dict] = []
    if text:
        items.append({"type": "text", "content": text})

    genie_results = state.get("genie_results") or []
    charts_per_query = state.get("charts") or []
    logger.info(
        "synthesize: INPUT n_genie_results=%d charts_per_query_lengths=%s "
        "total_charts=%d text_chars=%d",
        len(genie_results),
        [len(c) for c in charts_per_query],
        sum(len(c) for c in charts_per_query),
        len(text or ""),
    )
    for i, r in enumerate(genie_results):
        table = r.get("table")
        if table and table.get("rows"):
            items.append({
                "type": "table",
                "content": {
                    "query": r.get("query", ""),
                    "columns": table["columns"],
                    "rows": table["rows"],
                },
            })
            logger.info(
                "synthesize: appended table[%d] n_rows=%d n_cols=%d",
                i, len(table["rows"]), len(table.get("columns") or []),
            )
        else:
            logger.info("synthesize: result[%d] no table/rows — skipping table item", i)
        charts_for_query = (
            charts_per_query[i] if i < len(charts_per_query) else []
        ) or []
        for j, chart in enumerate(charts_for_query):
            items.append({"type": "visualization", "content": chart})
            logger.info(
                "synthesize: appended visualization[%d.%d] type=%s title=%r",
                i, j,
                (chart.get("chart") or {}).get("type"),
                ((chart.get("title") or {}).get("text") or "")[:80],
            )
        if not charts_for_query:
            logger.info("synthesize: result[%d] 0 charts to append", i)

    if not items:
        items.append({"type": "text", "content": text or "(no answer)"})

    type_counts: dict[str, int] = {}
    for it in items:
        type_counts[it["type"]] = type_counts.get(it["type"], 0) + 1
    logger.info("synthesize: OUTPUT n_items=%d by_type=%s", len(items), type_counts)

    return {
        "response_text": text or "(no answer)",
        "output_items": items,
    }


@mlflow.trace(name="greeting")
def greeting_node(state: AgentState) -> dict:
    del state  # unused; LangGraph still passes it
    msg = (
        "Hi — ask me an Ashok Leyland business-metrics question "
        "(sales, production, dealer KPIs, aftermarket, etc.)."
    )
    return {
        "response_text": msg,
        "output_items": [{"type": "text", "content": msg}],
    }


def build_graph(checkpointer=None):
    analyst_subagent = build_subagent()

    g = StateGraph(AgentState)
    g.add_node("classify", classify_node)
    g.add_node("analyst_subagent", analyst_subagent)
    g.add_node("synthesize", synthesize_node)
    g.add_node("greeting", greeting_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route,
        {"analyst": "analyst_subagent", "smalltalk": "greeting"},
    )
    g.add_edge("analyst_subagent", "synthesize")
    g.add_edge("synthesize", END)
    g.add_edge("greeting", END)

    return g.compile(checkpointer=checkpointer) if checkpointer else g.compile()


_compiled = None


def get_compiled_graph(checkpointer=None):
    """Cache the compiled graph for the lifetime of the process."""
    global _compiled
    if _compiled is None:
        _compiled = build_graph(checkpointer=checkpointer)
    return _compiled
