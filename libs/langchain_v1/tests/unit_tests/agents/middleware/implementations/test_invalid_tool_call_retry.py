"""Tests for `InvalidToolCallRetryMiddleware`.

https://github.com/langchain-ai/langchain/issues/33504
"""

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.runtime import Runtime
from pydantic import Field

from langchain.agents.factory import create_agent
from langchain.agents.middleware import (
    InvalidToolCallRetryExceededError,
    InvalidToolCallRetryMiddleware,
)
from langchain.agents.middleware.invalid_tool_call_retry import InvalidToolCallRetryState

CALLS: list[dict[str, str]] = []


@tool
def write_file(file_path: str, content: str) -> str:
    """Write content to a file."""
    CALLS.append({"file_path": file_path, "content": content})
    return f"Wrote to {file_path}"


class ScriptedModel(GenericFakeChatModel):
    """Fake model that returns scripted messages and records what it was sent."""

    seen: list[list[Any]] = Field(default_factory=list)

    def bind_tools(
        self, tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool], **_: Any
    ) -> "ScriptedModel":
        del tools
        return self

    def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _model(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


def _malformed(call_id: str = "bad-1") -> AIMessage:
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "type": "invalid_tool_call",
                "id": call_id,
                "name": "write_file",
                "args": '{"file_path": "a.txt", "content": "hi"]',
                "error": "Expecting ',' delimiter: line 1 column 39 (char 38)",
            }
        ],
    )


def _valid(call_id: str = "good-1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "type": "tool_call",
                "id": call_id,
                "name": "write_file",
                "args": {"file_path": "a.txt", "content": "hi"},
            }
        ],
    )


@pytest.fixture(autouse=True)
def _reset_calls() -> Iterator[None]:
    CALLS.clear()
    yield
    CALLS.clear()


def test_without_middleware_agent_stops_on_malformed_call() -> None:
    """Baseline for the bug: the run ends after a malformed-only turn."""
    model = _model(_malformed(), _valid(), AIMessage(content="done"))
    agent = create_agent(model, tools=[write_file])

    result = agent.invoke({"messages": [HumanMessage("write a.txt")]})

    assert len(model.seen) == 1
    assert CALLS == []
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].invalid_tool_calls


def test_retries_and_runs_corrected_call() -> None:
    model = _model(_malformed(), _valid(), AIMessage(content="done"))
    agent = create_agent(model, tools=[write_file], middleware=[InvalidToolCallRetryMiddleware()])

    result = agent.invoke({"messages": [HumanMessage("write a.txt")]})

    assert len(model.seen) == 3
    assert CALLS == [{"file_path": "a.txt", "content": "hi"}]
    assert result["messages"][-1].content == "done"

    # The retry request carries an error result that names the parse error.
    retry_request = model.seen[1]
    errors = [m for m in retry_request if isinstance(m, ToolMessage) and m.tool_call_id == "bad-1"]
    assert len(errors) == 1
    assert errors[0].status == "error"
    assert "could not be parsed" in errors[0].text
    assert "Expecting ',' delimiter" in errors[0].text


async def test_retries_async() -> None:
    model = _model(_malformed(), _valid(), AIMessage(content="done"))
    agent = create_agent(model, tools=[write_file], middleware=[InvalidToolCallRetryMiddleware()])

    result = await agent.ainvoke({"messages": [HumanMessage("write a.txt")]})

    assert len(model.seen) == 3
    assert CALLS == [{"file_path": "a.txt", "content": "hi"}]
    assert result["messages"][-1].content == "done"


def test_stops_after_max_retries_with_end() -> None:
    model = _model(
        _malformed("bad-1"), _malformed("bad-2"), _malformed("bad-3"), AIMessage(content="never")
    )
    agent = create_agent(
        model, tools=[write_file], middleware=[InvalidToolCallRetryMiddleware(max_retries=2)]
    )

    result = agent.invoke({"messages": [HumanMessage("write a.txt")]})

    assert len(model.seen) == 3
    assert CALLS == []
    # Every malformed call has a matching error result, so the history can be replayed.
    answered = {m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)}
    assert answered == {"bad-1", "bad-2", "bad-3"}


def test_stops_after_max_retries_with_error() -> None:
    model = _model(_malformed("bad-1"), _malformed("bad-2"), AIMessage(content="never"))
    agent = create_agent(
        model,
        tools=[write_file],
        middleware=[InvalidToolCallRetryMiddleware(max_retries=1, exit_behavior="error")],
    )

    with pytest.raises(InvalidToolCallRetryExceededError, match="after 1 retry: write_file"):
        agent.invoke({"messages": [HumanMessage("write a.txt")]})
    assert CALLS == []


def test_retry_count_resets_after_a_good_turn() -> None:
    model = _model(
        _malformed("bad-1"),
        _valid("good-1"),
        _malformed("bad-2"),
        _valid("good-2"),
        AIMessage(content="done"),
    )
    agent = create_agent(
        model, tools=[write_file], middleware=[InvalidToolCallRetryMiddleware(max_retries=1)]
    )

    result = agent.invoke({"messages": [HumanMessage("write a.txt twice")]})

    assert len(CALLS) == 2
    assert result["messages"][-1].content == "done"


def test_unit_behavior() -> None:
    middleware = InvalidToolCallRetryMiddleware(max_retries=1)
    runtime = Runtime()

    # A plain answer needs nothing.
    state = InvalidToolCallRetryState(messages=[HumanMessage("hi"), AIMessage(content="hello")])
    assert middleware.after_model(state, runtime) is None

    # Valid calls next to malformed ones are left to the tools node.
    mixed = _valid()
    mixed.invalid_tool_calls = _malformed().invalid_tool_calls
    state = InvalidToolCallRetryState(messages=[HumanMessage("hi"), mixed])
    assert middleware.after_model(state, runtime) is None

    # A malformed call without an id can't get a result, so it is not retried.
    no_id = _malformed()
    no_id.invalid_tool_calls[0]["id"] = None
    state = InvalidToolCallRetryState(messages=[HumanMessage("hi"), no_id])
    assert middleware.after_model(state, runtime) is None

    # A malformed-only turn is retried.
    state = InvalidToolCallRetryState(messages=[HumanMessage("hi"), _malformed()])
    update = middleware.after_model(state, runtime)
    assert update is not None
    assert update["jump_to"] == "model"
    assert update["invalid_tool_call_retries"] == 1

    # A good turn resets the count.
    state = InvalidToolCallRetryState(
        messages=[HumanMessage("hi"), AIMessage(content="ok")], invalid_tool_call_retries=1
    )
    assert middleware.after_model(state, runtime) == {"invalid_tool_call_retries": 0}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_retries": 0}, "max_retries must be at least 1"),
        ({"exit_behavior": "explode"}, "Invalid exit_behavior"),
    ],
)
def test_invalid_config(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        InvalidToolCallRetryMiddleware(**kwargs)
