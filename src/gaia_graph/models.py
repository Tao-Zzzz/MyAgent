"""Model client abstraction used by graph nodes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from langchain_openai import ChatOpenAI

from gaia_graph.config import Settings, load_settings
from gaia_graph.tool_selection import tool_specs_prompt


class ModelClient(Protocol):
    """Small interface that keeps node code independent from SDK details."""

    def plan(self, question: str) -> str:
        """Create a short plan for answering the question."""

    def solve(self, question: str, plan: str) -> str:
        """Create a draft answer for the question."""

    def select_tools(self, question: str, plan: str, observations: str = "") -> str:
        """Return JSON describing tool calls to execute."""


@dataclass(frozen=True)
class MockModelClient:
    """Deterministic model client for tests and no-key environments."""

    model_name: str = "mock"

    def plan(self, question: str) -> str:
        return f"Understand the question, solve it directly, and format the answer: {question}"

    def solve(self, question: str, plan: str) -> str:
        return f"Draft answer for: {question}"

    def select_tools(self, question: str, plan: str, observations: str = "") -> str:
        lowered = question.lower()
        if "calculator:" in observations and "division by zero" in observations.lower():
            return json.dumps({"tool_calls": []})
        if "latest" in lowered or "today" in lowered or "current" in lowered:
            return json.dumps({"tool_calls": [{"name": "web_search", "args": {"query": question}}]})
        return json.dumps({"tool_calls": []})


class OpenAIModelClient:
    """OpenAI-compatible chat model client."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when mock mode is disabled")

        self._chat_model = ChatOpenAI(
            model=self.settings.openai_model,
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            temperature=0,
        )

    def plan(self, question: str) -> str:
        message = self._chat_model.invoke(
            [
                (
                    "system",
                    "Create a concise step-by-step plan for answering the user's question.",
                ),
                ("human", question),
            ]
        )
        return str(message.content).strip()

    def solve(self, question: str, plan: str) -> str:
        message = self._chat_model.invoke(
            [
                (
                    "system",
                    "Answer the user's question using the provided plan. Keep the answer concise.",
                ),
                ("human", f"Question: {question}\nPlan: {plan}"),
            ]
        )
        return str(message.content).strip()

    def select_tools(self, question: str, plan: str, observations: str = "") -> str:
        message = self._chat_model.invoke(
            [
                (
                    "system",
                    "You are a tool selector for a general-purpose agent. "
                    "Return JSON only with shape {\"tool_calls\": [{\"name\": ..., \"args\": {...}}]}. "
                    "Choose from the whitelisted tools below. "
                    "Do not invent tools. Prefer the smallest useful tool set.\n\n"
                    f"{tool_specs_prompt()}",
                ),
                ("human", f"Question: {question}\nPlan: {plan}\nObservations from previous attempts:\n{observations}"),
            ]
        )
        return str(message.content).strip()


def create_model_client(*, mock: bool = True, model: str | None = None) -> ModelClient:
    """Create the configured model client."""

    if mock:
        return MockModelClient(model_name=model or "mock")
    return OpenAIModelClient(load_settings(model=model))
