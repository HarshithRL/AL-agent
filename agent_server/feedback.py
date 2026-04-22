"""User feedback → MLflow Assessment.

One thin wrapper over ``mlflow.log_feedback`` (MLflow 3 assessments API).
Writes a HUMAN assessment named ``user_feedback`` onto an existing trace in
the active experiment so it can be queried later for aggregation / analysis.
"""

import logging

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType

logger = logging.getLogger(__name__)

ASSESSMENT_NAME = "user_feedback"


def log_user_feedback(
    trace_id: str,
    is_helpful: bool,
    comment: str | None,
    user_id: str,
) -> bool:
    """Attach a thumbs-up/down (+ optional comment) to the given trace.

    Returns True on success, False on any logging failure — callers translate
    that into HTTP status codes at the route boundary.
    """
    if not trace_id:
        logger.warning("log_user_feedback called without trace_id; skipping")
        return False

    try:
        source = AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id=user_id or "ui-user",
        )
        mlflow.log_feedback(
            trace_id=trace_id,
            name=ASSESSMENT_NAME,
            source=source,
            value=bool(is_helpful),
            rationale=comment if comment else None,
        )
        logger.info(
            "user_feedback logged: trace_id=%s helpful=%s has_comment=%s user=%s",
            trace_id, is_helpful, bool(comment), user_id,
        )
        return True
    except Exception as exc:
        logger.error("mlflow.log_feedback failed for trace_id=%s: %s", trace_id, exc)
        return False
