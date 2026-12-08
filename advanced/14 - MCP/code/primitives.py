"""The three server primitives: tools, resources, and prompts.

Each primitive knows how to describe itself for a */list result and how to run
its handler for a call/read/get, so the server only routes requests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]
    destructive: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {"destructiveHint": True} if self.destructive else {},
        }

    def call(self, arguments: dict[str, Any]) -> str:
        """Run the handler and serialize its result as JSON text."""
        return json.dumps(self.handler(**arguments))


@dataclass
class Resource:
    uri: str
    name: str
    description: str
    handler: Callable[[], str]
    mime_type: str = "text/plain"

    def describe(self) -> dict[str, Any]:
        return {"uri": self.uri, "name": self.name, "description": self.description}

    def read(self) -> str:
        text = self.handler()
        if not isinstance(text, str):
            raise TypeError("resource handler must return text")
        return text


@dataclass
class Prompt:
    name: str
    description: str
    arguments: list[str]
    handler: Callable[..., str]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "arguments": [{"name": argument, "required": True} for argument in self.arguments],
        }

    def render(self, arguments: dict[str, Any]) -> str:
        text = self.handler(**arguments)
        if not isinstance(text, str):
            raise TypeError("prompt handler must return text")
        return text
