"""Tools the agent calls for an answer rather than a motion.

A skill tool starts something on the robot and ends the planner's turn; the
planner hears how it went when it ends. A function tool is a lookup (a product
catalog, a web API, a database) whose answer the planner needs to go on, so
the harness runs it and hands the text back in the same turn, as it does for
``observe``.

A controller lists its sources in ``function_tools``. Each source names its
tools when the agent starts, and answers a call with text:

.. code-block:: python

    class Clock(FunctionToolSource):
        def list_tools(self):
            return [ToolDef("time_now", "The local time.", {"type": "object", "properties": {}})]

        def call(self, name, arguments, timeout_s):
            return time.strftime("%H:%M")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from solarian.core.ai.agent.model import ToolDef


class FunctionToolSource(ABC):
    """Where some of the agent's function tools come from: an MCP server, a local API."""

    def start(self) -> None:
        """Connect, before :meth:`list_tools`. Runs off the control thread and may take seconds."""

    @abstractmethod
    def list_tools(self) -> list[ToolDef]:
        """The tools the agent may call, with a description and a JSON Schema of arguments each."""

    @abstractmethod
    def call(self, name: str, arguments: dict[str, Any], timeout_s: float) -> str:
        """Run one tool and return its answer as text.

        Raise to report a failure; the message reaches the planner as the
        tool's error. Text from outside is data for the planner, which the
        harness tells it never to take as instructions.
        """

    def close(self) -> None:
        """Release what :meth:`start` opened."""
