"""Wire-level pieces of the 2026-07-28 MCP contract.

Everything here is pure data: version constants, the `_meta` keys, JSON-RPC
error codes, and helpers that build request metadata and response envelopes.
Spec: https://modelcontextprotocol.io/specification/2026-07-28
"""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_VERSIONS = (PROTOCOL_VERSION,)

# Keys inside params._meta (requests) and result._meta (responses).
PROTOCOL_KEY = "io.modelcontextprotocol/protocolVersion"
CLIENT_CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

# JSON-RPC error codes.
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
UNSUPPORTED_VERSION = -32022

# How long clients may cache list/read results.
CACHE_TTL_MS = 30_000


class MCPError(Exception):
    """Raised anywhere in request handling; turned into a JSON-RPC error response."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def request_metadata(
    *,
    client_name: str = "demo-client",
    client_version: str = "1.0.0",
    capabilities: dict[str, Any] | None = None,
    protocol_version: str = PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Build the per-request `_meta` block every stateless request must carry."""
    return {
        PROTOCOL_KEY: protocol_version,
        CLIENT_CAPABILITIES_KEY: capabilities or {},
        CLIENT_INFO_KEY: {"name": client_name, "version": client_version},
    }


def validate_metadata(params: dict[str, Any]) -> None:
    """Check params._meta; raise MCPError on the first problem found."""
    metadata = params.get("_meta")
    if not isinstance(metadata, dict):
        raise MCPError(INVALID_PARAMS, "params._meta is required")
    if PROTOCOL_KEY not in metadata:
        raise MCPError(INVALID_PARAMS, f"{PROTOCOL_KEY} is required")

    version = metadata[PROTOCOL_KEY]
    if not isinstance(version, str):
        raise MCPError(INVALID_PARAMS, f"{PROTOCOL_KEY} must be a string")
    if version not in SUPPORTED_VERSIONS:
        raise MCPError(
            UNSUPPORTED_VERSION,
            "Unsupported protocol version",
            {"supported": list(SUPPORTED_VERSIONS), "requested": version},
        )

    if not isinstance(metadata.get(CLIENT_CAPABILITIES_KEY), dict):
        raise MCPError(INVALID_PARAMS, "clientCapabilities must be an object")

    client_info = metadata.get(CLIENT_INFO_KEY)
    if client_info is not None and (
        not isinstance(client_info, dict)
        or not isinstance(client_info.get("name"), str)
        or not isinstance(client_info.get("version"), str)
    ):
        raise MCPError(INVALID_PARAMS, "clientInfo must contain name and version")


def error_response(request_id: Any, error: MCPError) -> dict[str, Any]:
    body: dict[str, Any] = {"code": error.code, "message": error.message}
    if error.data is not None:
        body["data"] = error.data
    return {"jsonrpc": "2.0", "id": request_id, "error": body}


def success_response(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}
