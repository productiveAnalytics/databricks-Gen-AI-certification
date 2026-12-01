import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles
from mlflow.genai.agent_server import AgentServer, setup_mlflow_git_based_version_tracking

# Load env vars from .env (local development only) before importing the agent
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

# Send the agent_server package's INFO logs to stdout so they show in the app logs
_logger = logging.getLogger("agent_server")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s [agent_server] %(levelname)s %(message)s"))
    _logger.addHandler(_handler)
_logger.setLevel(logging.INFO)
_logger.propagate = False

# Importing the agent registers its @invoke / @stream handlers with the server
import agent_server.agent  # noqa: E402
from agent_server.agent import MODEL_SERVICE, log_resolved_config, model_service_endpoint  # noqa: E402

log_resolved_config()

agent_server = AgentServer("ResponsesAgent")
# Module-level app so the server can run multiple workers
app = agent_server.app
setup_mlflow_git_based_version_tracking()


@app.get("/api/app-info")
def app_info():
    """Model service, the endpoint it routes to, and the MLflow experiment URL, for the UI header."""
    from databricks.sdk import WorkspaceClient

    exp_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
    experiment_url = None
    if exp_id:
        host = WorkspaceClient().config.host.rstrip("/")
        experiment_url = f"{host}/ml/experiments/{exp_id}"
    return {
        "modelService": MODEL_SERVICE,
        "endpoint": model_service_endpoint(),
        "experimentUrl": experiment_url,
    }

# Serve the chat UI at /. Mounted after the agent server's routes (/invocations,
# /health) so those match first.
_static_dir = Path(__file__).parent / "static"
app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")


def main():
    agent_server.run(app_import_string="agent_server.start_server:app")
