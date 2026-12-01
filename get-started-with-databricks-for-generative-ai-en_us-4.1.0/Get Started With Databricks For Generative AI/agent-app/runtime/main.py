"""Run the OpenAI Agents SDK agent through Agent Bricks Runtime."""

import logging
import os
import sys
from pathlib import Path

# Importing the agent is side-effect-free (no env is read until configure()), so it sits up top.
import uvicorn
from agent.agent import configure
from dotenv import load_dotenv

from databricks_agentkit import DurableAgentServer
from runtime.adapter import invoke, recover

# override=False so injected DATABRICKS_* (from `agentbricks dev -p` or the deploy platform) win over a
# checked-in .env.
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)
configure()

app = DurableAgentServer()
app.invoke(invoke)
app.recover(recover)

# --- Course additions (not in the Agent Bricks template) ---------------------
# Send the agent's INFO logs (for example, which UC function tools loaded) to
# stdout, so they show in the app's logs.
_agent_logger = logging.getLogger("agent")
if not _agent_logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s [agent] %(levelname)s %(message)s"))
    _agent_logger.addHandler(_handler)
_agent_logger.setLevel(logging.INFO)
_agent_logger.propagate = False

# The course's chat UI and the /api/app-info route its header reads. Mounted
# after DurableAgentServer's routes (/api/invocations/...) so those match first.
from fastapi.staticfiles import StaticFiles  # noqa: E402

from runtime.app_info import add_app_info_route  # noqa: E402

add_app_info_route(app)

# Agent memory: the signed-in user is stamped on each invocation, and
# the side panel reads the user's sessions from the Session Store (agent/memory.py).
from runtime.identity import UserIdMiddleware  # noqa: E402
from runtime.memory_routes import add_memory_routes  # noqa: E402

app.add_middleware(UserIdMiddleware)
add_memory_routes(app)

# The chat UI: a React app built with AppKit UI (source in ui/, built into static/)
app.mount("/", StaticFiles(directory=str(Path(__file__).parent / "static"), html=True), name="static")


def main() -> None:
    uvicorn.run("runtime.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
