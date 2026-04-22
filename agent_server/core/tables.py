"""Pandas helpers for the analyst subagent.

Loads a Genie result table into a DataFrame and renders either the full
table (<= PANDAS_ROW_THRESHOLD rows) or a describe+head+tail summary
(> threshold) for the reason node's prompt. Keeps the raw streamed table
unchanged — only the LLM-facing text is compressed.
"""

from typing import Optional

import pandas as pd

PANDAS_ROW_THRESHOLD = 25


def to_dataframe(table: dict) -> pd.DataFrame:
    cols = [c.get("name", "") for c in table.get("columns", [])]
    return pd.DataFrame(table.get("rows", []), columns=cols)


def summarize_table(table: Optional[dict]) -> Optional[dict]:
    if not table or not table.get("rows"):
        return None
    df = to_dataframe(table)
    n_rows, n_cols = df.shape
    if n_rows <= PANDAS_ROW_THRESHOLD:
        return {
            "mode": "raw",
            "n_rows": n_rows,
            "n_cols": n_cols,
            "rendered": df.to_string(index=False),
        }
    return {
        "mode": "summary",
        "n_rows": n_rows,
        "n_cols": n_cols,
        "describe": df.describe(include="all").to_string(),
        "head": df.head(5).to_string(index=False),
        "tail": df.tail(5).to_string(index=False),
    }
