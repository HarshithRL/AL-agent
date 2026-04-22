"""Simple agent endpoint test — send a query, print the raw response.

Authenticates via the Databricks SDK WorkspaceClient using a CLI profile,
so no manual token plumbing is needed.

Usage:
    python agent_server/tests/test_agent_endpoint.py --query "hello"

    python agent_server/tests/test_agent_endpoint.py \\
        --endpoint https://al-agent-7474648033503902.aws.databricksapps.com \\
        --profile dbc-25cc6fcc-9a1c \\
        --query "what were Q3 sales?"

Env vars (optional, override defaults):
    AL_AGENT_ENDPOINT          App base URL
    DATABRICKS_CONFIG_PROFILE  CLI profile name
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import requests
from databricks.sdk import WorkspaceClient


DEFAULT_ENDPOINT = "https://al-agent-7474648033503902.aws.databricksapps.com"
DEFAULT_PROFILE = "dbc-25cc6fcc-9a1c"


def hit(endpoint: str, headers: dict, query: str, route: str) -> dict:
    url = endpoint.rstrip("/") + route
    payload = {
        "input": [{"role": "user", "content": query}],
        "stream": False,
        "custom_inputs": {
            "sp_id": "sp-al-001",
            "user_name": "AL Test",
        },
    }
    r = requests.post(url, json=payload, headers=headers, timeout=300)
    print(f"HTTP {r.status_code}  POST {url}")
    try:
        return r.json()
    except ValueError:
        return {"raw_text": r.text}


def stream_invocations(endpoint: str, headers: dict, query: str) -> int:
    """Stream /invocations SSE and render each {type, content} event as it lands.

    Returns the number of structured items rendered (0 if the server returned
    no events). Renders via the same _render_* helpers used for /chat.
    """
    url = endpoint.rstrip("/") + "/invocations"
    payload = {
        "input": [{"role": "user", "content": query}],
        "stream": True,
        "custom_inputs": {"sp_id": "sp-al-001", "user_name": "AL Test"},
    }
    n = 0
    with requests.post(
        url, json=payload, headers=headers, stream=True, timeout=300
    ) as r:
        print(f"HTTP {r.status_code}  POST {url}  (streaming)")
        if r.status_code != 200:
            print(r.text)
            return 0
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                print(f"(unparseable event) {data[:200]}")
                continue
            structured = (event.get("custom_outputs") or {}).get("item")
            if not isinstance(structured, dict):
                print()
                print("=" * 80)
                print(f"[{n}] (no structured item) raw event keys={list(event.keys())}")
                print("=" * 80)
                print(json.dumps(event, indent=2, default=str)[:500])
                n += 1
                continue
            t = structured.get("type")
            content = structured.get("content")
            node = (event.get("custom_outputs") or {}).get("node", "?")
            print()
            print("=" * 80)
            print(f"[{n}] type={t}  (from node={node})")
            print("=" * 80)
            if t == "text":
                _render_text(content)
            elif t == "table":
                _render_table(content)
            elif t == "visualization":
                _render_visualization(content)
            else:
                print(json.dumps(structured, indent=2, default=str))
            n += 1
    return n


def _extract_items(response):
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        for key in ("items", "output", "response", "result", "content"):
            val = response.get(key)
            if isinstance(val, list) and val and isinstance(val[0], dict) and "type" in val[0]:
                return val
    return None


def _render_text(content):
    if isinstance(content, str):
        print(content)
    else:
        print(json.dumps(content, indent=2, default=str))


def _render_table(content):
    if not isinstance(content, dict):
        print(content)
        return
    query = content.get("query")
    columns = content.get("columns") or []
    rows = content.get("rows") or []
    if query:
        print(f"Query: {query}")
    col_names = [str(c.get("name", "")) for c in columns]
    col_types = [str(c.get("type", "")) for c in columns]
    widths = [max(len(n), len(t)) for n, t in zip(col_names, col_types)]
    for row in rows:
        for j, cell in enumerate(row):
            if j < len(widths):
                widths[j] = max(widths[j], len(str(cell)))
    if col_names:
        print(" | ".join(n.ljust(widths[j]) for j, n in enumerate(col_names)))
        print(" | ".join(t.ljust(widths[j]) for j, t in enumerate(col_types)))
        print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(str(cell).ljust(widths[j]) for j, cell in enumerate(row) if j < len(widths)))
    print(f"({len(rows)} rows)")


def _render_visualization(content):
    if not isinstance(content, dict):
        print(content)
        return
    chart_type = (content.get("chart") or {}).get("type", "?")
    title = (content.get("title") or {}).get("text", "")
    x_title = ((content.get("xAxis") or {}).get("title") or {}).get("text", "")
    y_title = ((content.get("yAxis") or {}).get("title") or {}).get("text", "")
    categories = (content.get("xAxis") or {}).get("categories") or []
    series = content.get("series") or []
    print(f"Chart: {chart_type}")
    if title:
        print(f"Title: {title}")
    print(f"xAxis: {x_title}  ({len(categories)} categories)")
    print(f"yAxis: {y_title}")
    for s in series:
        name = s.get("name", "?")
        data = s.get("data") or []
        numeric = [d for d in data if isinstance(d, (int, float))]
        summary = f"{len(data)} points"
        if numeric:
            summary += f"  first={data[0]}  last={data[-1]}  min={min(numeric)}  max={max(numeric)}"
        print(f"  series {name!r}: {summary}")


def render_response(response):
    items = _extract_items(response)
    if items is None:
        print(json.dumps(response, indent=2, default=str))
        return
    for i, item in enumerate(items):
        t = item.get("type") if isinstance(item, dict) else None
        content = item.get("content") if isinstance(item, dict) else item
        print()
        print("=" * 80)
        print(f"[{i}] type={t}")
        print("=" * 80)
        if t == "text":
            _render_text(content)
        elif t == "table":
            _render_table(content)
        elif t == "visualization":
            _render_visualization(content)
        else:
            print(json.dumps(item, indent=2, default=str))


def build_auth_headers(profile: str) -> dict:
    client = WorkspaceClient(profile=profile)
    headers_provider = client.config.authenticate
    headers = headers_provider() if callable(headers_provider) else dict(headers_provider)
    headers = dict(headers)
    headers.setdefault("Content-Type", "application/json")
    return headers


def main():
    # Windows consoles default to cp1252; agent responses contain em-dashes
    # and emoji that crash print(). Force UTF-8 for stdout/stderr.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

    p = argparse.ArgumentParser(
        description="Smoke-test the AL Agent /invocations endpoint."
    )
    p.add_argument(
        "--endpoint",
        default=os.environ.get("AL_AGENT_ENDPOINT", DEFAULT_ENDPOINT),
        help=f"App base URL (default: {DEFAULT_ENDPOINT})",
    )
    p.add_argument(
        "--profile",
        default=os.environ.get("DATABRICKS_CONFIG_PROFILE", DEFAULT_PROFILE),
        help=f"Databricks CLI profile (default: {DEFAULT_PROFILE})",
    )
    p.add_argument("--query", required=True, help="User message to send.")
    p.add_argument(
        "--legacy",
        action="store_true",
        help="Hit /invocations (MLflow shape) instead of /chat (structured items).",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help=(
            "Stream /invocations and render each event as it arrives "
            "(table -> chart -> text)."
        ),
    )
    args = p.parse_args()

    try:
        headers = build_auth_headers(args.profile)
    except Exception as exc:
        print(
            f"ERROR: Databricks SDK auth failed (profile={args.profile}): {exc}",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.stream:
        n = stream_invocations(args.endpoint, headers, args.query)
        print()
        print(f"({n} events streamed)")
        return

    route = "/invocations" if args.legacy else "/chat"
    response = hit(args.endpoint, headers, args.query, route)
    render_response(response)


if __name__ == "__main__":
    main()
