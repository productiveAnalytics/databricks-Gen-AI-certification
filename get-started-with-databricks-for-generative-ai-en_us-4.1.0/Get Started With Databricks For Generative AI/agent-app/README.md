# Product assistant (Agent Bricks project)

The shared product assistant for **Get Started with Databricks for Generative AI**.

For new custom agents written in code, Databricks recommends the **Agent Bricks CLI**
(`databricks-agentbricks`, Beta): `agentbricks init` creates a project from a framework
template, `agentbricks dev` runs it locally, and `agentbricks deploy` provisions the
resources in `agent.toml` and deploys the agent to Agent Runtime on Databricks Apps.

This project was created with `agentbricks init --framework openai` (databricks-agentbricks
0.10.0) and then customized for the course. The course doesn't run the CLI live: so the
courseware stays stable while the CLI is in Beta, the course's Workspace-Setup notebook
deploys this folder as an app, and does the work `agentbricks deploy` would do (env vars,
grants, the trace experiment, and the memory and session stores).

| Path | What it is |
|---|---|
| `agent.toml` | The managed resources the agent uses: 2 UC function tools (`search_products`, `get_product_details`), a Memory Store, a Session Store, and tracing. The agent's **Setup checklist** in the Agents UI reads it. |
| `agent/agent.py` | The agent: model, instructions, and tools (OpenAI Agents SDK) |
| `agent/prompts/system_prompt.md` | The agent's instructions |
| `agent/checkpoints.py`, `agent/mcps.py` | Template files: approval checkpoints and extra MCP servers (none) |
| `runtime/main.py` | Starts `DurableAgentServer`, which serves the agent at `/api/invocations` |
| `runtime/adapter.py` | Translates invocations to and from the agent |
| `runtime/app_info.py` | Course addition: the model and MLflow info in the chat UI header |
| `agent/memory.py` | Course addition: ties the stores to the signed-in user (session ownership, the side panel's session list) and adds saved facts to the instructions |
| `runtime/identity.py`, `runtime/memory_routes.py` | Course additions: the signed-in user, and the side panel's session routes |
| `ui/` | Course addition: the chat UI source (React + Databricks AppKit UI) |
| `runtime/static/` | The built chat UI (`cd ui && npm run build`), served at `/` |
| `app.yaml` | How Databricks Apps starts the app, and its settings |
| `pyproject.toml` | The Python libraries the app needs |
| `AGENTKIT_CONTRACT.md` | The template's runtime contract (request format, tools, tracing) |

Differences from a fresh `agentbricks init` project:

- Memory uses the template's managed stores, scoped to the signed-in user: a **Session
  Store** for each conversation's transcript (short-term memory) and a **Memory Store** for
  the facts the agent saves with `remember` (long-term memory). `agent/memory.py` also adds
  the user's saved facts to the instructions on every turn, checks that a session belongs to
  the user, and lists their sessions for the chat UI's side panel (which also has a
  light/dark mode toggle). There's no Runtime Store: invocation state is in memory.
- The UC function tools run as the app's service principal (`auth = "app"` in `agent.toml`).
- The sample tools (`get_current_time`, `send_message`) and the template's tests are removed.

## Local development

```bash
cp .env.example .env               # set DATABRICKS_CONFIG_PROFILE (and, optionally, dev stores)
uv run start-server                # agent + built UI on http://localhost:8000
cd ui && npm install && npm run dev  # optional: UI with hot reload on :5173, /api proxied to :8000
cd ui && npm run build             # rebuild runtime/static after UI changes
```

Locally, the signed-in user is the user of your Databricks profile. The managed stores
are off locally unless `.env` sets `AGENT_SESSION_STORE` and `AGENT_MEMORY_STORE`; use your
own dev stores (`agentbricks memory stores create`, `agentbricks sessions stores create`)
so test data stays out of the course's stores.
