"""Settings + factories (LLM, Genie, WorkspaceClient).

Databricks auth chain (used by ChatDatabricks, GenieService, WorkspaceClient):

- **Databricks App runtime**: the App injects `DATABRICKS_HOST`,
  `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET` for the App's service
  principal. `WorkspaceClient()` with no args picks them up automatically.
- **Local dev**: the SDK looks up `DATABRICKS_HOST` + `DATABRICKS_TOKEN`,
  then `DATABRICKS_CONFIG_PROFILE` (reads `~/.databrickscfg`), in that order.

Nothing in this module hard-codes credentials — everything flows through
the SDK's default auth chain so the same code runs in both environments.
"""

import os
from dataclasses import dataclass

from databricks_langchain import ChatDatabricks


@dataclass(frozen=True)
class Settings:
    # Databricks workspace
    DATABRICKS_HOST: str = os.environ.get("DATABRICKS_HOST", "")

    # MLflow
    MLFLOW_TRACKING_URI: str = os.environ.get("MLFLOW_TRACKING_URI", "databricks")
    MLFLOW_EXPERIMENT_NAME: str = os.environ.get("MLFLOW_EXPERIMENT_NAME", "")
    MLFLOW_EXPERIMENT_ID: str = os.environ.get("MLFLOW_EXPERIMENT_ID", "")

    # LLM — one Databricks foundation-model endpoint
    LLM_ENDPOINT_NAME: str = os.environ.get(
        "LLM_ENDPOINT_NAME", "databricks-claude-opus-4-7"
    )

    # Lightweight LLM for chart/graph spec generation (nano class).
    CHART_LLM_ENDPOINT_NAME: str = os.environ.get(
        "CHART_LLM_ENDPOINT_NAME", "databricks-gpt-5-nano"
    )

    # Genie Space — Ashok Leyland business metrics
    GENIE_SPACE_ID: str = os.environ.get("GENIE_SPACE_ID", "***")
    GENIE_SPACE_DESCRIPTION: str = os.environ.get(
        "GENIE_SPACE_DESCRIPTION",
        "Ashok Leyland sales, production, aftermarket, and dealer KPIs",
    )

    # Runtime — aligned with AL_ENV in app.yaml / databricks.yml
    ENV: str = os.environ.get("AL_ENV", "development")
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")


settings = Settings()


def get_llm(endpoint: str | None = None, temperature: float = 0.0) -> ChatDatabricks:
    """Thin factory over ChatDatabricks — workspace-auth, no gateway URL."""
    return ChatDatabricks(
        endpoint=endpoint or settings.LLM_ENDPOINT_NAME,
    )


def get_chart_llm() -> ChatDatabricks:
    """Lightweight LLM for Highcharts spec generation — nano-class model."""
    return ChatDatabricks(endpoint=settings.CHART_LLM_ENDPOINT_NAME)


def get_workspace_client():
    """Return a Databricks `WorkspaceClient` using the default auth chain.

    Module-level cached — the SDK client is threadsafe and constructing a
    fresh one per call adds a round-trip for the auth probe. See the auth
    chain note at the top of this file.
    """
    global _workspace_client
    if _workspace_client is None:
        from databricks.sdk import WorkspaceClient
        _workspace_client = WorkspaceClient()
    return _workspace_client


def get_genie_service():
    """Cached GenieService client bound to the workspace's default auth.

    Replaces the old `databricks_langchain.genie.GenieAgent` path, which
    collapses the SQL result and NL commentary into a single assistant
    message — unstable to parse. GenieService talks to the Genie REST API
    directly via the SDK and returns structured `GenieResult` objects with
    the DataFrame, generated SQL, and any NL text as separate fields.
    """
    global _genie_service
    if _genie_service is None:
        if not settings.GENIE_SPACE_ID:
            raise RuntimeError(
                "GENIE_SPACE_ID env var is not set — configure it in app.yaml "
                "or databricks.yml (see plan file §4 and §2)."
            )
        from core.genie_service import GenieService

        _genie_service = GenieService(ws=get_workspace_client())
    return _genie_service


# Module-level client caches — lazily populated by the getters above.
_workspace_client = None
_genie_service = None
