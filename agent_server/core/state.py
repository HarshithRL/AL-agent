from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Shared state for supervisor and analyst subagent.

    Overlapping keys (messages, subagent_output) let the compiled analyst
    subagent read/write the same state object when added as a node in the
    supervisor graph.
    """

    messages: Annotated[list, add_messages]
    user_query: str
    intent: str                        # classify_node: "analyst" | "smalltalk"

    plan_queries: list[str]            # analyst.plan_node
    genie_results: list[dict]          # analyst.genie_query_node: [{query, answer, table, error}]
    charts: list[list[dict]]           # analyst.visualize_node: per-result Highcharts configs
    table_summaries: list[Optional[dict]]  # analyst.summarize_node: per-result pandas summary or None
    analysis_text: str                 # analyst.reason_node

    subagent_output: Optional[dict]    # envelope read by synthesize_node
    response_text: str                 # final text returned to the caller
    output_items: list[dict]           # synthesize_node: [{type, content}, ...]
