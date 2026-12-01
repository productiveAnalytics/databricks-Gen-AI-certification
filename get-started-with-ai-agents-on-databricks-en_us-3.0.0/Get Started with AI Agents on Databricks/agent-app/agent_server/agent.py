"""Customer service agent.

An OpenAI Agents SDK agent that:
  - calls a Unity Gateway model service for reasoning,
  - uses the SQL functions in a Unity Catalog schema as tools, through the
    Databricks managed MCP server for that schema,
  - logs every request as an MLflow trace.

MLflow AgentServer exposes the two handlers below at /invocations.
"""

import logging
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import AsyncGenerator

import mlflow
from agents import (
    Agent,
    ModelSettings,
    Runner,
    set_default_openai_api,
    set_default_openai_client,
)
from agents.tracing import set_trace_processors
from databricks.sdk import WorkspaceClient
from databricks_openai import AsyncDatabricksOpenAI
from databricks_openai.agents import McpServer
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from agent_server.utils import (
    build_mcp_url,
    get_session_id,
    normalize_history,
    process_agent_stream_events,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Configuration (set as app env vars at deploy time; see app.yaml)
# ---------------------------------------------------------------------------
# Unity Gateway model service the agent calls, e.g. dbacademy.datasets.agent-training-model
MODEL_SERVICE = os.environ["MODEL_SERVICE"]
# Schema whose UC SQL functions become the agent's tools, e.g. dbacademy.datasets
TOOLS_SCHEMA = os.environ.get("TOOLS_SCHEMA", "dbacademy.datasets")

INSTRUCTIONS = (Path(__file__).parent / "prompts" / "system_prompt.md").read_text()

# Route model calls through Unity Gateway, where permissions, rate limits, and
# usage tracking apply.
set_default_openai_client(AsyncDatabricksOpenAI(use_ai_gateway=True))
set_default_openai_api("chat_completions")
# Send traces to MLflow only (not to OpenAI's tracing service)
set_trace_processors([])
mlflow.openai.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)


def model_settings() -> ModelSettings:
    """Claude model services need extended thinking turned off for tool calling
    in chat_completions mode; other model families need no special settings."""
    if "claude" in MODEL_SERVICE.lower():
        return ModelSettings(extra_body={"thinking": {"type": "disabled"}})
    return ModelSettings()


def tools_mcp_server(workspace_client: WorkspaceClient) -> McpServer:
    """Managed MCP server exposing every SQL function in TOOLS_SCHEMA as a tool."""
    catalog, schema = TOOLS_SCHEMA.split(".")
    return McpServer(
        url=build_mcp_url(f"/api/2.0/mcp/functions/{catalog}/{schema}", workspace_client),
        name=f"{TOOLS_SCHEMA} UC functions",
        workspace_client=workspace_client,
    )


async def connect_mcp_servers(
    stack: AsyncExitStack, servers: list[McpServer]
) -> list[McpServer]:
    """Connect each MCP server and confirm it can list its tools.

    A server that can't connect or list tools is skipped (and logged), so the
    agent still answers with whatever tools are available instead of failing
    the whole request.
    """
    healthy = []
    for server in servers:
        try:
            connected = await stack.enter_async_context(server)
            await connected.list_tools()
            healthy.append(connected)
        except Exception:
            logger.warning("MCP server %r unavailable; continuing without it.", server.name, exc_info=True)
    return healthy


def create_agent(mcp_servers: list[McpServer]) -> Agent:
    return Agent(
        name="Customer Service Agent",
        instructions=INSTRUCTIONS,
        model=MODEL_SERVICE,
        model_settings=model_settings(),
        mcp_servers=mcp_servers,
    )


def _start_trace(request: ResponsesAgentRequest) -> None:
    """Group multi-turn conversations into one MLflow session."""
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    _start_trace(request)
    # The app's service principal calls the tools, so it needs EXECUTE on the
    # functions (granted in Workspace-Setup).
    async with AsyncExitStack() as stack:
        servers = await connect_mcp_servers(stack, [tools_mcp_server(WorkspaceClient())])
        agent = create_agent(servers)
        messages = normalize_history([i.model_dump() for i in request.input])
        result = await Runner.run(agent, messages)
        return ResponsesAgentResponse(output=[item.to_input_item() for item in result.new_items])


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    _start_trace(request)
    async with AsyncExitStack() as stack:
        servers = await connect_mcp_servers(stack, [tools_mcp_server(WorkspaceClient())])
        agent = create_agent(servers)
        messages = normalize_history([i.model_dump() for i in request.input])
        result = Runner.run_streamed(agent, input=messages)
        async for event in process_agent_stream_events(result.stream_events()):
            yield event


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
            "GET", f"/api/2.1/unity-catalog/model-services/{MODEL_SERVICE}"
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
        logger.warning("Could not read routing for model service %s", MODEL_SERVICE, exc_info=True)
    return os.environ.get("MODEL_SERVED_BY") or None


_endpoint_cache: str | None = None


def log_resolved_config() -> None:
    """Log the deploy-time configuration once at startup (visible in app logs)."""
    logger.info(
        "Resolved app config: model_service=%s tools_schema=%s experiment_id=%s",
        MODEL_SERVICE,
        TOOLS_SCHEMA,
        os.environ.get("MLFLOW_EXPERIMENT_ID", "(none)"),
    )
