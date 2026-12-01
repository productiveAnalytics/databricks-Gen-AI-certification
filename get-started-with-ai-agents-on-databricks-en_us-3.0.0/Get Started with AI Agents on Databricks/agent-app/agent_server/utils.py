from typing import AsyncGenerator, AsyncIterator
from uuid import uuid4

from agents.result import StreamEvent
from databricks.sdk import WorkspaceClient
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentStreamEvent


def get_session_id(request: ResponsesAgentRequest) -> str | None:
    """Return the conversation ID for the request, if the client sent one."""
    if request.context and request.context.conversation_id:
        return request.context.conversation_id
    if request.custom_inputs and isinstance(request.custom_inputs, dict):
        return request.custom_inputs.get("session_id")
    return None


def build_mcp_url(path: str, workspace_client: WorkspaceClient) -> str:
    """Turn a managed MCP path (e.g. /api/2.0/mcp/functions/cat/sch) into a full URL."""
    return f"{workspace_client.config.host.rstrip('/')}{path}"


def normalize_history(items: list[dict]) -> list[dict]:
    """Reduce conversation messages to plain {role, content} dicts.

    On multi-turn requests the client replays earlier turns. After MLflow parses
    the request, each message carries extra fields (type="message", status=None,
    id), and its content may be a string or a list of text parts. The agent runs
    in chat_completions mode, whose converter rejects assistant messages in that
    shape ("Unhandled item type or structure"), so keep only role and text.
    Other items (tool calls, tool outputs) pass through unchanged.
    """
    text_part_types = {"output_text", "input_text", "text"}
    normalized: list[dict] = []
    for item in items:
        if isinstance(item, dict) and item.get("type", "message") == "message" and "role" in item:
            content = item.get("content")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") in text_part_types
                )
            normalized.append({"role": item["role"], "content": content or ""})
        else:
            normalized.append(item)
    return normalized


async def process_agent_stream_events(
    async_stream: AsyncIterator[StreamEvent],
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Convert OpenAI Agents SDK stream events into Responses API stream events."""
    curr_item_id = str(uuid4())
    async for event in async_stream:
        if event.type == "raw_response_event":
            event_data = event.data.model_dump()
            if event_data["type"] == "response.output_item.added":
                curr_item_id = str(uuid4())
                event_data["item"]["id"] = curr_item_id
            elif event_data.get("item") is not None and event_data["item"].get("id") is not None:
                event_data["item"]["id"] = curr_item_id
            elif event_data.get("item_id") is not None:
                event_data["item_id"] = curr_item_id
            yield event_data
        elif event.type == "run_item_stream_event" and event.item.type == "tool_call_output_item":
            yield ResponsesAgentStreamEvent(
                type="response.output_item.done",
                item=event.item.to_input_item(),
            )
