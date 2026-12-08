"""A stateless MCP server: registration decorators plus a method dispatch table.

`handle()` validates the JSON-RPC envelope and per-request metadata, then looks
the method up in `_methods`. Every method handler takes `params` and returns
the payload of a complete result; failures are raised as MCPError and turned
into JSON-RPC errors in one place.
"""

from __future__ import annotations

from typing import Any, Callable

from primitives import Prompt, Resource, Tool
from protocol import (
    CACHE_TTL_MS,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    SERVER_INFO_KEY,
    SUPPORTED_VERSIONS,
    MCPError,
    error_response,
    success_response,
    validate_metadata,
)

MethodHandler = Callable[[dict[str, Any]], dict[str, Any]]


class MCPServer:
    def __init__(
        self,
        name: str,
        *,
        version: str = "0.2.0",
        instructions: str = "",
    ) -> None:
        self.name = name
        self.server_info = {"name": name, "version": version}
        self.instructions = instructions
        self.tools: dict[str, Tool] = {}
        self.resources: dict[str, Resource] = {}
        self.prompts: dict[str, Prompt] = {}

        # method name -> (handler, whether the result may be cached by clients)
        self._methods: dict[str, tuple[MethodHandler, bool]] = {
            "server/discover": (self._discover, True),
            "tools/list": (self._list_tools, True),
            "tools/call": (self._call_tool, False),
            "resources/list": (self._list_resources, True),
            "resources/read": (self._read_resource, True),
            "prompts/list": (self._list_prompts, True),
            "prompts/get": (self._get_prompt, False),
        }

    # ---- registration -------------------------------------------------------

    def tool(
        self,
        name: str,
        description: str,
        schema: dict[str, Any],
        *,
        destructive: bool = False,
    ):
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[name] = Tool(name, description, schema, fn, destructive)
            return fn

        return decorator

    def resource(self, uri: str, name: str, description: str):
        def decorator(fn: Callable[[], str]) -> Callable[[], str]:
            self.resources[uri] = Resource(uri, name, description, fn)
            return fn

        return decorator

    def prompt(self, name: str, description: str, arguments: list[str]):
        def decorator(fn: Callable[..., str]) -> Callable[..., str]:
            self.prompts[name] = Prompt(name, description, arguments, fn)
            return fn

        return decorator

    # ---- request handling ---------------------------------------------------

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Handle one JSON-RPC message; returns None for notifications."""
        if not isinstance(message, dict):
            return error_response(None, MCPError(INVALID_REQUEST, "request must be an object"))
        if "id" not in message:
            return None

        request_id = message["id"]
        try:
            method, params = self._parse_envelope(message)
            validate_metadata(params)
            entry = self._methods.get(method)
            if entry is None:
                raise MCPError(METHOD_NOT_FOUND, f"unknown method: {method}")
            handler, cacheable = entry
            result = self._complete(handler(params), cacheable=cacheable)
        except MCPError as error:
            return error_response(self._safe_id(request_id), error)
        return success_response(request_id, result)

    @staticmethod
    def _safe_id(request_id: Any) -> Any:
        """Echo the id back only if it is a valid JSON-RPC id."""
        return request_id if type(request_id) in (str, int) else None

    @staticmethod
    def _parse_envelope(message: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            raise MCPError(INVALID_REQUEST, "invalid JSON-RPC request")
        if type(message["id"]) not in (str, int):
            raise MCPError(INVALID_REQUEST, "id must be a string or integer")
        params = message.get("params", {})
        if not isinstance(params, dict):
            raise MCPError(INVALID_PARAMS, "params must be an object")
        return message["method"], params

    def _complete(self, payload: dict[str, Any], *, cacheable: bool) -> dict[str, Any]:
        result = {
            "resultType": "complete",
            **payload,
            "_meta": {SERVER_INFO_KEY: self.server_info},
        }
        if cacheable:
            result.update({"ttlMs": CACHE_TTL_MS, "cacheScope": "private"})
        return result

    # ---- shared param helpers ----------------------------------------------

    @staticmethod
    def _lookup(registry: dict[str, Any], key: Any, what: str) -> Any:
        if not isinstance(key, str) or key not in registry:
            raise MCPError(INVALID_PARAMS, f"missing or unknown {what}")
        return registry[key]

    @staticmethod
    def _arguments(params: dict[str, Any]) -> dict[str, Any]:
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise MCPError(INVALID_PARAMS, "arguments must be an object")
        return arguments

    @staticmethod
    def _sorted_descriptions(registry: dict[str, Any]) -> list[dict[str, Any]]:
        return [registry[key].describe() for key in sorted(registry)]

    # ---- method handlers ----------------------------------------------------

    def _discover(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "supportedVersions": list(SUPPORTED_VERSIONS),
            "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
            "instructions": self.instructions,
        }

    def _list_tools(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"tools": self._sorted_descriptions(self.tools)}

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        tool: Tool = self._lookup(self.tools, params.get("name"), "tool name")
        arguments = self._arguments(params)
        try:
            output = tool.call(arguments)
        except Exception:
            raise MCPError(INTERNAL_ERROR, "tool handler failed") from None
        return {"content": [{"type": "text", "text": output}], "isError": False}

    def _list_resources(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"resources": self._sorted_descriptions(self.resources)}

    def _read_resource(self, params: dict[str, Any]) -> dict[str, Any]:
        resource: Resource = self._lookup(self.resources, params.get("uri"), "resource URI")
        try:
            text = resource.read()
        except Exception:
            raise MCPError(INTERNAL_ERROR, "resource handler failed") from None
        return {"contents": [{"uri": resource.uri, "mimeType": resource.mime_type, "text": text}]}

    def _list_prompts(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"prompts": self._sorted_descriptions(self.prompts)}

    def _get_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        prompt: Prompt = self._lookup(self.prompts, params.get("name"), "prompt name")
        arguments = self._arguments(params)
        try:
            text = prompt.render(arguments)
        except Exception:
            raise MCPError(INTERNAL_ERROR, "prompt handler failed") from None
        return {"messages": [{"role": "user", "content": {"type": "text", "text": text}}]}
