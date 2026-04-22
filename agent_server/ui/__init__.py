"""Flask app for the AL Agent chat UI.

Mounted onto the MLflow AgentServer ASGI app at /ui (see start_server.py).
Serves static HTML/CSS/JS plus the feedback sink — the browser POSTs chat
turns directly to /invocations, and feedback to /ui/feedback.
"""

from flask import Flask, render_template, jsonify, request

flask_app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
    static_url_path="/static",
)


@flask_app.route("/")
def index():
    return render_template("chat.html")


@flask_app.route("/healthz")
def healthz():
    return jsonify({"ok": True})


@flask_app.route("/feedback", methods=["POST"])
def feedback():
    """Forward a thumbs-up/down (+ optional comment) to MLflow as an Assessment."""
    data = request.get_json(silent=True) or {}
    trace_id = (data.get("trace_id") or "").strip()
    is_helpful = data.get("is_helpful")
    comment = (data.get("comment") or "").strip() or None
    user_id = (data.get("user_id") or "ui-user").strip()

    if not trace_id:
        return jsonify({"error": "trace_id is required"}), 400
    if is_helpful is None:
        return jsonify({"error": "is_helpful is required"}), 400

    from feedback import log_user_feedback  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # resolved at runtime via start_server.py sys.path

    ok = log_user_feedback(trace_id, bool(is_helpful), comment, user_id)
    if not ok:
        return jsonify({"error": "Failed to log feedback to MLflow"}), 500
    return jsonify({"status": "recorded"})
