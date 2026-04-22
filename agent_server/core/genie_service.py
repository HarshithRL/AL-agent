# pyright: reportOptionalMemberAccess=false, reportOptionalIterable=false, reportAttributeAccessIssue=false
"""GenieService — direct Databricks Genie API client.

Bypasses `databricks_langchain.genie.GenieAgent` (which mixes SQL result
and NL text into the same message, making the table unstable to parse).
Uses the SDK's `ws.genie.*` calls to get the SQL result as a typed table
separately from any NL text response.

Auth: `WorkspaceClient()` with no args picks up `DATABRICKS_HOST` +
`DATABRICKS_CLIENT_ID` + `DATABRICKS_CLIENT_SECRET` inside a Databricks
App, or falls back to PAT / config profile locally.

Single entry point: `ask(question, space_id) -> GenieResult`. The result
exposes the DataFrame, generated SQL, and any NL text as separate fields
so downstream code (visualize, reason) can consume them deterministically.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import (
    BadRequest,
    NotFound,
    PermissionDenied,
    ResourceDoesNotExist,
    TooManyRequests,
    Unauthenticated,
)

logger = logging.getLogger(__name__)


@dataclass
class GenieResult:
    """Complete result from a Genie ask() call."""

    status: str
    df: Optional[pd.DataFrame] = None
    sql: Optional[str] = None
    text: Optional[str] = None
    description: Optional[str] = None

    conversation_id: Optional[str] = None
    message_id: Optional[str] = None

    trace: list[dict] = field(default_factory=list)

    feedback: Optional[str] = None
    error: Optional[str] = None
    is_truncated: bool = False
    row_count: int = 0
    total_row_count: int = 0


class GenieAuthError(Exception):
    pass


class GenieSpaceError(Exception):
    pass


class GenieQueryError(Exception):
    pass


TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "FEEDBACK_NEEDED"}


class GenieService:
    """Databricks Genie API client via the official SDK."""

    def __init__(
        self,
        ws: Optional[WorkspaceClient] = None,
        host: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
    ):
        try:
            if ws is not None:
                self.ws = ws
            elif host and client_id and client_secret:
                self.ws = WorkspaceClient(
                    host=host, client_id=client_id, client_secret=client_secret,
                )
            else:
                # Default auth chain: picks up DATABRICKS_HOST +
                # DATABRICKS_CLIENT_ID/SECRET in the App, or PAT / profile locally.
                self.ws = WorkspaceClient()
            logger.info("GenieService: init OK")
        except Exception as exc:
            raise GenieAuthError(f"WorkspaceClient init failed: {exc}") from exc

    def validate_auth(self) -> bool:
        try:
            list(self.ws.warehouses.list())
            logger.info("GenieService: auth OK")
            return True
        except (Unauthenticated, PermissionDenied) as exc:
            raise GenieAuthError(f"Auth failed: {exc}") from exc

    def ask(
        self,
        question: str,
        space_id: str,
        conversation_id: Optional[str] = None,
        timeout: int = 300,
        on_status: Optional[Callable[[str, float], None]] = None,
    ) -> GenieResult:
        result = GenieResult(status="IN_PROGRESS")

        try:
            conv_id, msg_id = self._submit(question, space_id, conversation_id)
            result.conversation_id = conv_id
            result.message_id = msg_id
        except (GenieAuthError, GenieSpaceError, GenieQueryError) as exc:
            result.status = "FAILED"
            result.error = str(exc)
            return result

        msg, status = self._poll(
            space_id, conv_id, msg_id, timeout, result.trace, on_status
        )

        if status in ("TIMEOUT", "FAILED"):
            result.status = status
            if status == "TIMEOUT":
                result.error = f"Timed out after {timeout}s"
            else:
                err = getattr(msg, "error", None) if msg is not None else None
                result.error = str(err) if err else "Query failed"
            return result

        result.status = status
        self._extract_attachments(msg, result)

        att_id = getattr(result, "_attachment_id", None)
        if status == "COMPLETED" and att_id:
            try:
                df, meta = self._fetch_dataframe(space_id, conv_id, msg_id, att_id)
                result.df = df
                result.row_count = meta["row_count"]
                result.total_row_count = meta["total_row_count"]
                result.is_truncated = meta["is_truncated"]
            except Exception as exc:
                logger.exception("GenieService: fetch failed: %s", exc)
                result.error = f"Data fetch failed: {exc}"

        return result

    def _submit(
        self, question: str, space_id: str, conv_id: Optional[str]
    ) -> tuple[str, str]:
        try:
            if conv_id:
                logger.info(
                    "GenieService: follow-up | conv=%s | q=%r", conv_id, question[:120]
                )
                resp = self.ws.genie.create_message(space_id, conv_id, question)
                inner = resp.response if hasattr(resp, "response") else resp
                msg_id = (
                    getattr(inner, "message_id", None)
                    or getattr(inner, "id", None)
                    or (
                        inner.message.id
                        if hasattr(inner, "message") and inner.message
                        else None
                    )
                )
                if not msg_id:
                    raise GenieQueryError("No message_id in create_message response")
                return conv_id, msg_id
            else:
                logger.info(
                    "GenieService: new conv | space=%s | q=%r", space_id, question[:120]
                )
                resp = self.ws.genie.start_conversation(space_id, question)
                inner = resp.response
                return inner.conversation_id, inner.message_id
        except (Unauthenticated, PermissionDenied) as exc:
            raise GenieAuthError(str(exc)) from exc
        except (NotFound, ResourceDoesNotExist) as exc:
            raise GenieSpaceError(f"Space '{space_id}' not found: {exc}") from exc
        except BadRequest as exc:
            raise GenieQueryError(f"Bad request: {exc}") from exc
        except (GenieAuthError, GenieSpaceError, GenieQueryError):
            raise
        except Exception as exc:
            raise GenieQueryError(f"Submit failed: {exc}") from exc

    def _poll(self, space_id, conv_id, msg_id, timeout, trace, on_status):
        start = time.time()
        interval = 2.0
        last_status = None
        retries = 0

        while True:
            elapsed = round(time.time() - start, 1)
            if elapsed > timeout:
                trace.append({"status": "TIMEOUT", "elapsed_s": elapsed})
                return None, "TIMEOUT"

            try:
                msg = self.ws.genie.get_message(space_id, conv_id, msg_id)
                retries = 0
            except TooManyRequests:
                retries += 1
                if retries > 3:
                    return None, "FAILED"
                time.sleep(min(interval * (2 ** retries), 30))
                continue
            except (Unauthenticated, PermissionDenied):
                return None, "FAILED"
            except Exception:
                retries += 1
                if retries > 3:
                    return None, "FAILED"
                time.sleep(interval)
                continue

            status = msg.status.value if msg.status else "UNKNOWN"
            if status != last_status:
                trace.append({"status": status, "elapsed_s": elapsed})
                logger.info(
                    "GenieService: %s → %s (%.1fs)",
                    last_status or "START", status, elapsed,
                )
                last_status = status
                if on_status:
                    on_status(status, elapsed)

            if status in TERMINAL:
                return msg, status

            time.sleep(interval)
            interval = min(interval * 1.5, 10.0)

    def _extract_attachments(self, msg, result: GenieResult) -> None:
        result._attachment_id = None  # type: ignore[attr-defined]
        if not msg or not getattr(msg, "attachments", None):
            return

        for att in msg.attachments:
            att_id = getattr(att, "id", None) or getattr(att, "attachment_id", None)

            if hasattr(att, "query") and att.query is not None:
                result._attachment_id = att_id  # type: ignore[attr-defined]
                result.sql = getattr(att.query, "query", None)
                result.description = getattr(att.query, "description", None)

            if hasattr(att, "text") and att.text is not None:
                content = getattr(att.text, "content", None)
                if content:
                    if result.status == "FEEDBACK_NEEDED":
                        result.feedback = content
                    else:
                        result.text = content

    def _fetch_dataframe(
        self, space_id, conv_id, msg_id, attachment_id
    ) -> tuple[pd.DataFrame, dict]:
        logger.info("GenieService: fetch | att=%s", attachment_id)

        resp = self.ws.genie.get_message_attachment_query_result(
            space_id, conv_id, msg_id, attachment_id
        )

        stmt = resp.statement_response
        manifest = stmt.manifest
        result_data = stmt.result

        col_names: list[str] = []
        col_types: list[str] = []
        for col in manifest.schema.columns:
            col_names.append(col.name)
            col_types.append(col.type_name.value if col.type_name else "STRING")

        raw_rows: list[list[Any]] = []
        if hasattr(result_data, "data_typed_array") and result_data.data_typed_array:
            for typed_row in result_data.data_typed_array:
                row: list[Any] = []
                for i, val in enumerate(typed_row.values):
                    raw = val.str if hasattr(val, "str") and val.str is not None else None
                    row.append(_cast(raw, col_types[i]))
                raw_rows.append(row)
        elif hasattr(result_data, "data_array") and result_data.data_array:
            for arr_row in result_data.data_array:
                row = []
                for i, val in enumerate(arr_row):
                    row.append(_cast(val, col_types[i]))
                raw_rows.append(row)

        df = pd.DataFrame(raw_rows, columns=col_names)
        total = manifest.total_row_count or len(raw_rows)
        is_truncated = bool(manifest.truncated) or total > 5000

        if is_truncated:
            logger.warning(
                "GenieService: TRUNCATED | got=%d | total=%d", len(raw_rows), total
            )
        logger.info("GenieService: %d rows × %d cols", len(df), len(df.columns))

        # Stash typed column info on the DataFrame for downstream consumers
        # (visualize_node needs {name, type} — preserving the Genie-reported
        # types beats guessing from pandas dtypes).
        df.attrs["column_types"] = list(zip(col_names, col_types))

        return df, {
            "row_count": len(df),
            "total_row_count": total,
            "is_truncated": is_truncated,
        }

    def re_execute(
        self, space_id: str, conv_id: str, msg_id: str, att_id: str
    ) -> tuple[pd.DataFrame, dict]:
        self.ws.genie.execute_message_attachment_query(
            space_id, conv_id, msg_id, att_id
        )
        return self._fetch_dataframe(space_id, conv_id, msg_id, att_id)

    def cleanup(self, space_id: str, conversation_id: str) -> None:
        try:
            self.ws.genie.delete_conversation(space_id, conversation_id)
            logger.info("GenieService: cleanup conv=%s", conversation_id)
        except Exception:
            pass


_COMMA_RE = re.compile(r"[,\s]")
_PCT_RE = re.compile(r"%$")


def _cast(raw: Any, type_name: str) -> Any:
    """Cast Genie's FORMAT_NUMBER string values back to numeric types."""
    if raw is None:
        return None

    s = str(raw).strip()

    if s.endswith("%"):
        try:
            return float(_PCT_RE.sub("", _COMMA_RE.sub("", s)))
        except (ValueError, TypeError):
            return s

    if type_name in ("INT", "BIGINT", "LONG", "SHORT", "TINYINT"):
        try:
            return int(_COMMA_RE.sub("", s).split(".")[0])
        except (ValueError, TypeError):
            return s

    if type_name in ("FLOAT", "DOUBLE", "DECIMAL"):
        try:
            return float(_COMMA_RE.sub("", s))
        except (ValueError, TypeError):
            return s

    if type_name == "BOOLEAN":
        return s.lower() in ("true", "1")

    cleaned = _COMMA_RE.sub("", s)
    if cleaned.replace(".", "", 1).replace("-", "", 1).isdigit():
        try:
            return int(cleaned) if "." not in cleaned else float(cleaned)
        except (ValueError, TypeError):
            pass

    return s
