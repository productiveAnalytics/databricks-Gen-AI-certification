"""Course-specific routes: /api/app-info, which the chat UI header reads.

Not part of the Agent Bricks template. It shows learners which model service the
app calls, the model it routes to, and a link to the app's MLflow experiment.
"""

import logging
import os

from databricks.sdk import WorkspaceClient
from fastapi import FastAPI

from agent.agent import MODEL

logger = logging.getLogger(__name__)

_endpoint_cache: str | None = None


def model_service_endpoint() -> str | None:
    """Name of the model endpoint the model service routes to, for the UI.

    Read live from the model service's Unity Catalog routing config so the UI
    reflects any routing change; falls back to MODEL_SERVED_BY (set at deploy
    time) if the lookup fails. The result is cached after the first success.
    """
    global _endpoint_cache
    if _endpoint_cache:
        return _endpoint_cache
    try:
        resp = WorkspaceClient().api_client.do(
            "GET", f"/api/2.1/unity-catalog/model-services/{MODEL}"
        )
        destinations = ((resp.get("config") or {}).get("routing") or {}).get("destinations") or []
        if destinations:
            # Use the destination carrying all traffic if there is one, else the first
            dest = next((d for d in destinations if d.get("traffic_percentage") == 100), destinations[0])
            model = (dest.get("pay_per_token_config") or {}).get("model") or dest.get("name")
            if model:
                _endpoint_cache = model.removeprefix("models/").removeprefix("system.ai.")
                return _endpoint_cache
    except Exception:
        logger.warning("Could not read routing for model service %s", MODEL, exc_info=True)
    return os.environ.get("MODEL_SERVED_BY") or None


def add_app_info_route(app: FastAPI) -> None:
    @app.get("/api/app-info")
    def app_info():
        """Model service, the endpoint it routes to, and the MLflow experiment URL."""
        exp_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
        experiment_url = None
        if exp_id:
            host = WorkspaceClient().config.host.rstrip("/")
            experiment_url = f"{host}/ml/experiments/{exp_id}"
        return {
            "modelService": MODEL,
            "endpoint": model_service_endpoint(),
            "experimentUrl": experiment_url,
        }
