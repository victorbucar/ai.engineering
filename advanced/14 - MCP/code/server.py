"""Phase 11 Lesson 14: a stateless MCP server and in-process client.

Implements the 2026-07-28 request contract with per-request metadata,
server/discover, typed results, and the three server primitives. The transport
is in memory so the protocol remains visible and the demo stays stdlib-only.
Spec: https://modelcontextprotocol.io/specification/2026-07-28

Layout:
  protocol.py    constants, request metadata, MCPError, response envelopes
  primitives.py  Tool / Resource / Prompt
  mcp_server.py  MCPServer: registration decorators + method dispatch table
  mcp_client.py  MCPClient: in-process JSON-RPC client
  server.py      this file: the demo server's tools/resources/prompts + walkthrough

Run: python server.py
"""

from __future__ import annotations

import json
from typing import Any

from mcp_client import MCPClient
from mcp_server import MCPServer
from protocol import SERVER_INFO_KEY, request_metadata  # noqa: F401  (re-exported)

server = MCPServer(
    "demo-server",
    instructions="Use add for arithmetic and request approval before delete_user.",
)


# ---- tools ------------------------------------------------------------------


@server.tool(
    "add",
    "Add two integers and return the sum.",
    {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)
def add(a: int, b: int) -> dict[str, int]:
    return {"sum": a + b}


@server.tool(
    "delete_user",
    "Delete a user by id. Mutating; requires approval.",
    {
        "type": "object",
        "properties": {"user_id": {"type": "integer"}},
        "required": ["user_id"],
    },
    destructive=True,
)
def delete_user(user_id: int) -> dict[str, Any]:
    return {"deleted": user_id, "note": "simulated"}

@server.tool(
    "subtract",
    "subtract two integers and return the subtraction.",
    {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)
def subtract(a: int, b: int) -> dict[str, int]:
    return {"subtract": a - b}

# ---- resources --------------------------------------------------------------


@server.resource("config://app", "app-config", "Application config as JSON text.")
def app_config() -> str:
    return json.dumps({"env": "prod", "region": "us-east-1"})


# ---- prompts ----------------------------------------------------------------


@server.prompt("code_review", "Review code in a language.", ["language", "code"])
def code_review(language: str, code: str) -> str:
    return f"You are a senior {language} reviewer. Review for correctness and style:\n\n{code}"


# ---- walkthrough ------------------------------------------------------------


def main() -> None:
    client = MCPClient(server)

    discovery = client.request("server/discover")
    info = discovery["_meta"][SERVER_INFO_KEY]
    print(f"Discovered {info['name']} (protocol {discovery['supportedVersions'][0]})")

    tools = client.request("tools/list")["tools"]
    print(f"\n{len(tools)} tool(s) discovered:")
    for tool in tools:
        flag = " [destructive]" if tool.get("annotations", {}).get("destructiveHint") else ""
        print(f"  - {tool['name']}{flag}: {tool['description']}")

    add_result = client.request("tools/call", {"name": "add", "arguments": {"a": 40, "b": 2}})
    print("\nCall add(40, 2) ->", add_result["content"][0]["text"])

    resources = client.request("resources/list")["resources"]
    print(f"\n{len(resources)} resource(s): {resources[0]['uri']}")
    config = client.request("resources/read", {"uri": "config://app"})
    print("Read config://app ->", config["contents"][0]["text"])

    prompt = client.request(
        "prompts/get",
        {"name": "code_review", "arguments": {"language": "Python", "code": "x = 1\n"}},
    )
    print("\nRender code_review prompt ->", prompt["messages"][0]["content"]["text"][:80])


if __name__ == "__main__":
    main()
