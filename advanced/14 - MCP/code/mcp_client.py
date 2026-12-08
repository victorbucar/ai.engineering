"""An in-process MCP client: builds JSON-RPC requests and calls the server directly."""

from __future__ import annotations

from typing import Any

from mcp_server import MCPServer
from protocol import request_metadata


class MCPClient:
    def __init__(self, server: MCPServer) -> None:
        self.server = server
        self._id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        request_params = {**(params or {}), "_meta": request_metadata()}
        response = self.server.handle(
            {"jsonrpc": "2.0", "id": self._id, "method": method, "params": request_params}
        )
        if response is None:
            raise RuntimeError("request did not receive a response")
        if "error" in response:
            raise RuntimeError(response["error"]["message"])
        return response["result"]
