"""Retry model turns whose only tool calls could not be parsed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired

from langchain_core.messages import AIMessage, ToolMessage
from typing_extensions import override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    PrivateStateAttr,
    ResponseT,
    hook_config,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.messages import AnyMessage, InvalidToolCall
    from langgraph.runtime import Runtime


class InvalidToolCallRetryState(AgentState[ResponseT]):
    """State schema for `InvalidToolCallRetryMiddleware`.

    Type Parameters:
        ResponseT: The type of the structured response. Defaults to `Any`.
    """

    invalid_tool_call_retries: NotRequired[Annotated[int, PrivateStateAttr]]
    """Consecutive model turns retried because their tool calls could not be parsed."""


class InvalidToolCallRetryExceededError(Exception):
    """Raised when the model keeps returning tool calls that cannot be parsed.

    Only raised when `exit_behavior` is `'error'`.
    """

    def __init__(self, retries: int, invalid_tool_calls: Sequence[InvalidToolCall]) -> None:
        """Initialize the exception.

        Args:
            retries: Number of retries already made.
            invalid_tool_calls: The invalid tool calls from the last model turn.
        """
        self.retries = retries
        self.invalid_tool_calls = list(invalid_tool_calls)
        names = ", ".join(sorted({tc.get("name") or "unknown" for tc in invalid_tool_calls}))
        msg = (
            f"Model returned tool calls that could not be parsed after {retries} "
            f"retr{'y' if retries == 1 else 'ies'}: {names}"
        )
        super().__init__(msg)


def _default_error_message(tool_call: InvalidToolCall) -> str:
    name = tool_call.get("name") or "unknown"
    detail = tool_call.get("error")
    reason = f": {detail}" if detail else "."
    return (
        f"Error: the arguments for tool `{name}` could not be parsed{reason} "
        "Call the tool again with valid JSON arguments."
    )


def _last_ai_message(messages: Sequence[AnyMessage]) -> tuple[AIMessage | None, set[str]]:
    """Return the last `AIMessage` and the ids of the tool results that follow it."""
    answered: set[str] = set()
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message, answered
        if isinstance(message, ToolMessage):
            answered.add(message.tool_call_id)
    return None, answered


class InvalidToolCallRetryMiddleware(
    AgentMiddleware[InvalidToolCallRetryState[ResponseT], ContextT, ResponseT]
):
    """Let the model retry when its only tool calls had malformed arguments.

    When a provider cannot parse a tool call's arguments (for example, truncated or
    invalid JSON), the call is stored in `AIMessage.invalid_tool_calls` and
    `AIMessage.tool_calls` is empty. Without this middleware the agent treats that turn
    as a final answer and stops, so the tool never runs.

    With this middleware, such a turn gets an error `ToolMessage` for each malformed
    call, explaining what failed, and the agent calls the model again so it can resend
    corrected calls. Retries are counted per consecutive malformed turn and capped by
    `max_retries`; any turn that is not retried resets the count.

    Turns that also contain valid tool calls are left alone: the valid calls run, and
    the agent already reports the malformed ones to the model on its next call.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import InvalidToolCallRetryMiddleware

        agent = create_agent(
            "openai:gpt-5.5",
            tools=[...],
            middleware=[InvalidToolCallRetryMiddleware(max_retries=2)],
        )
        ```
    """

    state_schema = InvalidToolCallRetryState  # type: ignore[assignment]

    def __init__(
        self,
        *,
        max_retries: int = 2,
        exit_behavior: Literal["end", "error"] = "end",
    ) -> None:
        """Initialize the middleware.

        Args:
            max_retries: Maximum consecutive model turns to retry. Must be at least 1.
            exit_behavior: What to do when the model still returns only malformed tool
                calls after `max_retries` retries.

                - `'end'`: Stop the run, as the agent does without this middleware.
                    The malformed calls stay in the history with error results.
                - `'error'`: Raise `InvalidToolCallRetryExceededError`.

        Raises:
            ValueError: If `max_retries` is less than 1 or `exit_behavior` is invalid.
        """
        super().__init__()
        if max_retries < 1:
            msg = f"max_retries must be at least 1, got {max_retries}"
            raise ValueError(msg)
        if exit_behavior not in {"end", "error"}:
            msg = f"Invalid exit_behavior: {exit_behavior}. Must be 'end' or 'error'"
            raise ValueError(msg)
        self.max_retries = max_retries
        self.exit_behavior = exit_behavior

    @hook_config(can_jump_to=["model"])
    @override
    def after_model(
        self, state: InvalidToolCallRetryState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Send malformed tool calls back to the model as errors and retry.

        Args:
            state: The current agent state.
            runtime: The langgraph runtime.

        Returns:
            A state update that jumps back to the model when a retry is due, a reset of
                the retry count when needed, or `None`.

        Raises:
            InvalidToolCallRetryExceededError: If retries are exhausted and
                `exit_behavior` is `'error'`.
        """
        retries = state.get("invalid_tool_call_retries", 0)
        reset = {"invalid_tool_call_retries": 0} if retries else None

        last_ai, answered = _last_ai_message(state["messages"])
        if last_ai is None or last_ai.tool_calls:
            return reset

        pending = [
            tc
            for tc in last_ai.invalid_tool_calls
            if tc.get("id") is not None and tc.get("id") not in answered
        ]
        if not pending:
            return reset

        errors = [
            ToolMessage(
                content=_default_error_message(tc),
                name=tc.get("name") or "unknown",
                tool_call_id=tc["id"],  # type: ignore[typeddict-item]
                status="error",
            )
            for tc in pending
        ]

        if retries >= self.max_retries:
            if self.exit_behavior == "error":
                raise InvalidToolCallRetryExceededError(retries, pending)
            return {"messages": errors, "invalid_tool_call_retries": 0}

        return {
            "messages": errors,
            "invalid_tool_call_retries": retries + 1,
            "jump_to": "model",
        }

    @hook_config(can_jump_to=["model"])
    async def aafter_model(
        self, state: InvalidToolCallRetryState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Async version of `after_model`.

        Args:
            state: The current agent state.
            runtime: The langgraph runtime.

        Returns:
            Same as `after_model`.
        """
        return self.after_model(state, runtime)
