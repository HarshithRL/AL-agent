# pyright: reportPrivateImportUsage=false, reportIncompatibleMethodOverride=false, reportArgumentType=false, reportCallIssue=false
"""Agent entry point — ResponsesAgent subclass registered via set_model().

Pyright directives above silence four mlflow-stub mismatches that are
runtime-valid (documented public re-exports, async overrides of sync base
methods, dict literals for typed response models).
"""

import logging
import uuid

import mlflow
import mlflow.langchain
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from mlflow.genai.agent_server import invoke, stream
from mlflow.models import set_model
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from core.config import settings
from core.graph import get_compiled_graph

logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)

# ── MLflow setup (runs on import) ──
# Prefer MLFLOW_EXPERIMENT_ID first: DAB injects it deterministically from the
# `mlflow-experiment` app resource. Fall back to the name path only for local
# dev where the user might export the path but not the ID.
import mlflow

mlflow.langchain.autolog(disable=True)

_experiment = None
if settings.MLFLOW_EXPERIMENT_ID:
    try:
        _experiment = mlflow.set_experiment(experiment_id=settings.MLFLOW_EXPERIMENT_ID)
        logger.info("MLflow experiment bound by ID: %s", settings.MLFLOW_EXPERIMENT_ID)
    except Exception as exc:
        logger.warning("MLflow set_experiment(id=%s) failed: %s",
                       settings.MLFLOW_EXPERIMENT_ID, exc)

if _experiment is None and settings.MLFLOW_EXPERIMENT_NAME:
    try:
        _experiment = mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        logger.info("MLflow experiment bound by name: %s",
                    settings.MLFLOW_EXPERIMENT_NAME)
    except Exception as exc:
        logger.warning("MLflow set_experiment(name=%s) failed: %s",
                       settings.MLFLOW_EXPERIMENT_NAME, exc)

if _experiment is None:
    logger.warning(
        "No MLflow experiment bound — traces will land in the default "
        "experiment. Set MLFLOW_EXPERIMENT_ID (from DAB) or MLFLOW_EXPERIMENT_NAME."
    )

# ── Skeleton checkpointer (swap for Lakebase/Async saver later) ──
_checkpointer = InMemorySaver()


def _extract_query(req: ResponsesAgentRequest) -> str:
    for msg in reversed(req.input or []):
        if getattr(msg, "role", None) == "user":
            content = getattr(msg, "content", "")
            if isinstance(content, list):
                return " ".join(
                    c.get("text", "") for c in content if isinstance(c, dict)
                )
            return content or ""
    return ""


def _structured_item(kind: str, content, label: str) -> tuple[dict, dict]:
    """Build (standard_item, structured_payload) for a stream event.

    The `item` keeps the Responses-spec shape so vanilla clients still
    parse; the structured payload goes to custom_outputs["item"] and
    carries the UI-facing {type, content} identical to /chat output_items.
    """
    item = {
        "type": "message",
        "id": f"msg_{uuid.uuid4().hex[:12]}",
        "role": "assistant",
        "content": [{"type": "output_text", "text": (label or "")[:500]}],
    }
    structured = {"type": kind, "content": content}
    return item, structured


def _stream_event(item: dict, structured: dict, idx: int,
                  request_id: str, node: str,
                  trace_id: str = "") -> ResponsesAgentStreamEvent:
    co = {
        "item": structured,
        "request_id": request_id,
        "node": node,
    }
    if trace_id:
        co["mlflow_trace_id"] = trace_id
    return ResponsesAgentStreamEvent(
        type="response.output_item.done",
        item_id=item["id"],
        output_index=idx,
        item=item,
        custom_outputs=co,
    )


def _current_mlflow_trace_id() -> str:
    span = mlflow.get_current_active_span()
    return str(
        getattr(span, "request_id", "")
        or getattr(span, "_trace_id", "")
        or ""
    )


class AnalystAgent(ResponsesAgent):
    """Ashok Leyland analyst — routes /invocations to predict()/predict_stream()."""

    async def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        request_id = str(uuid.uuid4())
        user_query = _extract_query(request)
        mlflow.update_current_trace(
            tags={
                "request_id": request_id,
                "user_query": user_query[:250],
                "env": settings.ENV,
            }
        )

        with mlflow.start_span(name="graph_invoke") as span:
            span.set_attributes(
                {"request_id": request_id, "user_query_chars": len(user_query)}
            )
            graph = get_compiled_graph(checkpointer=_checkpointer)
            result = await graph.ainvoke(
                {
                    "user_query": user_query,
                    "messages": [HumanMessage(content=user_query)],
                },
                config={"configurable": {"thread_id": request_id}},
            )
            span.set_attributes(
                {
                    "intent": result.get("intent", ""),
                    "n_plan_queries": len(result.get("plan_queries", []) or []),
                    "n_genie_results": len(result.get("genie_results", []) or []),
                    "analysis_chars": len(result.get("analysis_text", "") or ""),
                }
            )

        mlflow.update_current_trace(tags={"intent": result.get("intent", "")})
        text = result.get("response_text", "")

        # Surface the MLflow trace id so the UI can attach user feedback
        # (thumbs-up/down + comment) to this exact trace as an Assessment.
        _active_span = mlflow.get_current_active_span()
        mlflow_trace_id = str(
            getattr(_active_span, "request_id", "")
            or getattr(_active_span, "_trace_id", "")
            or ""
        )

        return ResponsesAgentResponse(
            output=[
                {
                    "type": "message",
                    "id": f"msg_{uuid.uuid4().hex[:12]}",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            custom_outputs={
                "request_id": request_id,
                "mlflow_trace_id": mlflow_trace_id,
            },
        )

    async def predict_stream(self, request: ResponsesAgentRequest):
        """Sequential streaming — emits table(s) → chart(s) → text in natural
        production order as each corresponding state key lands. Each event
        carries the same {type, content} payload as /chat output_items in
        custom_outputs["item"].
        """
        request_id = str(uuid.uuid4())
        user_query = _extract_query(request)
        mlflow.update_current_trace(tags={
            "request_id": request_id,
            "user_query": user_query[:250],
            "env": settings.ENV,
            "streaming": "true",
        })

        graph = get_compiled_graph(checkpointer=_checkpointer)
        idx = 0
        emitted_tables: set[int] = set()
        emitted_charts: set[int] = set()
        emitted_text = False
        greeting_emitted = False

        with mlflow.start_span(name="graph_invoke") as span:
            span.set_attributes({"request_id": request_id, "streaming": True})
            trace_id = _current_mlflow_trace_id()

            async for ns, chunk in graph.astream(
                {
                    "user_query": user_query,
                    "messages": [HumanMessage(content=user_query)],
                },
                config={"configurable": {"thread_id": request_id}},
                stream_mode="updates",
                subgraphs=True,
            ):
                del ns  # namespace only needed so subagent updates are visible
                if not isinstance(chunk, dict):
                    continue
                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue

                    # table events — as genie_query lands
                    if "genie_results" in update:
                        for i, r in enumerate(update["genie_results"] or []):
                            if i in emitted_tables:
                                continue
                            table = r.get("table")
                            if table and table.get("rows"):
                                item, s = _structured_item(
                                    "table",
                                    {
                                        "query": r.get("query", ""),
                                        "columns": table["columns"],
                                        "rows": table["rows"],
                                    },
                                    f"Table for: {(r.get('query') or '')[:80]}",
                                )
                                yield _stream_event(
                                    item, s, idx, request_id, "genie_query",
                                    trace_id=trace_id,
                                )
                                idx += 1
                            emitted_tables.add(i)

                    # chart events — as visualize lands
                    if "charts" in update:
                        for i, chart_list in enumerate(update["charts"] or []):
                            if i in emitted_charts:
                                continue
                            for chart in (chart_list or []):
                                title = (chart.get("title") or {}).get(
                                    "text", "chart"
                                )
                                item, s = _structured_item(
                                    "visualization", chart, f"Chart: {title}"
                                )
                                yield _stream_event(
                                    item, s, idx, request_id, "visualize",
                                    trace_id=trace_id,
                                )
                                idx += 1
                            emitted_charts.add(i)

                    # text event — as reason lands (analyst path)
                    if "analysis_text" in update and not emitted_text:
                        text = update["analysis_text"] or ""
                        if text:
                            item, s = _structured_item("text", text, text)
                            yield _stream_event(
                                item, s, idx, request_id, "reason",
                                trace_id=trace_id,
                            )
                            idx += 1
                            emitted_text = True

                    # greeting/fallback text event
                    if (node_name in ("greeting", "synthesize")
                            and not emitted_text
                            and not greeting_emitted):
                        text = update.get("response_text")
                        if text:
                            item, s = _structured_item("text", text, text)
                            yield _stream_event(
                                item, s, idx, request_id, node_name,
                                trace_id=trace_id,
                            )
                            idx += 1
                            greeting_emitted = True

            if idx == 0:
                item, s = _structured_item("text", "(no answer)", "(no answer)")
                yield _stream_event(
                    item, s, idx, request_id, "fallback", trace_id=trace_id,
                )
                idx += 1

            span.set_attributes({
                "n_events": idx,
                "emitted_text": emitted_text or greeting_emitted,
            })


# ── Register with AgentServer ──
agent = AnalystAgent()
set_model(agent)


@invoke()
async def handle_invoke(request):
    return await agent.predict(request)


@stream()
async def handle_stream(request):
    async for chunk in agent.predict_stream(request):
        yield chunk


# ── Structured /chat endpoint ──
# Returns the user-facing shape:
#   {object, request_id, output: [{type: "text"|"table"|"visualization", content: ...}, ...]}
# Mounted on the AgentServer's ASGI app in start_server.py.

def _extract_query_dict(body: dict) -> str:
    msgs = body.get("input") if isinstance(body, dict) else None
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    return " ".join(
                        c.get("text", "") for c in content if isinstance(c, dict)
                    )
                return content or ""
    if isinstance(body, dict) and isinstance(body.get("query"), str):
        return body["query"]
    return ""


@mlflow.trace(name="chat_invoke")
async def chat_endpoint(request):
    """Starlette-compatible POST /chat handler returning structured items."""
    from starlette.responses import JSONResponse  # local import: only chat needs it

    body = await request.json()
    user_query = _extract_query_dict(body)
    request_id = str(uuid.uuid4())

    mlflow.update_current_trace(
        tags={
            "request_id": request_id,
            "user_query": user_query[:250],
            "endpoint": "/chat",
        }
    )

    graph = get_compiled_graph(checkpointer=_checkpointer)
    result = await graph.ainvoke(
        {
            "user_query": user_query,
            "messages": [HumanMessage(content=user_query)],
        },
        config={"configurable": {"thread_id": request_id}},
    )

    items = result.get("output_items") or []
    if not items:
        items = [{"type": "text", "content": result.get("response_text", "(no answer)")}]

    _active_span = mlflow.get_current_active_span()
    mlflow_trace_id = str(
        getattr(_active_span, "request_id", "")
        or getattr(_active_span, "_trace_id", "")
        or ""
    )

    return JSONResponse({
        "object": "response",
        "request_id": request_id,
        "mlflow_trace_id": mlflow_trace_id,
        "output": items,
    })
