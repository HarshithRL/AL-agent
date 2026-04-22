"""Entry point — imports agent (registers handlers) then boots AgentServer."""

import logging
import os

logging.basicConfig(
    level="INFO",
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

# Must be set BEFORE any mlflow import path in `agent`.
os.environ.setdefault("MLFLOW_TRACKING_URI", "databricks")

import agent  # noqa: E402,F401  # pyright: ignore[reportUnusedImport]  # side-effect import registers @invoke/@stream handlers

from mlflow.genai.agent_server import AgentServer  # noqa: E402
from asgiref.wsgi import WsgiToAsgi  # noqa: E402
from starlette.routing import Route  # noqa: E402

from agent import chat_endpoint  # noqa: E402
from ui import flask_app  # noqa: E402

agent_server = AgentServer("ResponsesAgent")
app = agent_server.app

app.router.routes.append(Route("/chat", chat_endpoint, methods=["POST"]))
app.mount("/ui", WsgiToAsgi(flask_app))


def main():
    agent_server.run(app_import_string="start_server:app")


if __name__ == "__main__":
    main()
