from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware.summarization import (
    _DEFAULT_MESSAGES_TO_KEEP,
    _DEFAULT_TRIM_TOKEN_LIMIT,
    DEFAULT_SUMMARY_PROMPT,
    ContextSize,
    TokenCounter,
)
from langchain.agents.middleware.summarization import (
    SummarizationMiddleware as LCSummarizationMiddleware,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    add_notification_metadata,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import BaseTool
from langgraph.types import Command

if TYPE_CHECKING:
    from langchain.agents.middleware.summarization import Summarizer


SUMMARIZATION_EVENT_KEY = "_summarization_event"

logger = logging.getLogger(__name__)


_BEDROCK_PROVIDERS = frozenset(
    {
        "bedrock",
        "bedrock_converse",
    }
)

_NATIVE_REASONING_BLOCK_TYPES = frozenset(
    {
        "thinking",
        "redacted_thinking",
        "reasoning_content",
    }
)


class SummarizationEvent(TypedDict):
    cutoff_index: int
    cutoff_message_id: NotRequired[str | None]
    summary_message: HumanMessage
    file_path: str | None
    created_at_index: NotRequired[int]


class TriggerClause(TypedDict, total=False):
    tokens: int
    messages: int
    fraction: float


class SummarizationState(AgentState):
    _summarization_event: Annotated[
        NotRequired[SummarizationEvent | None],
        PrivateStateAttr,
    ]


def _bound_reasoning_types(message: AIMessage) -> frozenset[str]:
    provider = message.response_metadata.get("model_provider")

    if provider is None:
        return _NATIVE_REASONING_BLOCK_TYPES

    model = str(message.response_metadata.get("model_name", "")).lower()

    if provider == "anthropic" or (
        provider in _BEDROCK_PROVIDERS and ("claude" in model or "anthropic" in model)
    ):
        return _NATIVE_REASONING_BLOCK_TYPES | {"reasoning"}

    return frozenset()


def _drop_bound_reasoning(message: AnyMessage) -> AnyMessage:
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message

    bound = _bound_reasoning_types(message)

    content = [
        block
        for block in message.content
        if not (isinstance(block, dict) and block.get("type") in bound)
    ]

    if len(content) == len(message.content):
        return message

    return message.model_copy(update={"content": content})


def _resolve_cutoff_index(
    messages: list[AnyMessage],
    event: SummarizationEvent,
) -> int:
    cutoff_id = event.get("cutoff_message_id")

    if cutoff_id:
        for index, message in enumerate(messages):
            if message.id == cutoff_id:
                return index

    return event["cutoff_index"]


def _cutoff_message_id(
    messages: list[AnyMessage],
    cutoff_index: int,
) -> str | None:
    if 0 <= cutoff_index < len(messages):
        return messages[cutoff_index].id

    return None


import inspect


def _token_counter_accepts_tools(
    counter: TokenCounter,
) -> bool | None:
    try:
        parameters = inspect.signature(counter).parameters
    except (TypeError, ValueError):
        return None

    for param in parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True

        if param.name == "tools" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True

    return False


class _DeepAgentsSummarizationMiddleware(AgentMiddleware):
    state_schema = SummarizationState

    def __init__(
        self,
        model: str | BaseChatModel,
        *,
        trigger: ContextSize
        | TriggerClause
        | list[ContextSize | TriggerClause]
        | None = None,
        keep: ContextSize = ("messages", _DEFAULT_MESSAGES_TO_KEEP),
        token_counter: TokenCounter = count_tokens_approximately,
        summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
        trim_tokens_to_summarize: int | None = _DEFAULT_TRIM_TOKEN_LIMIT,
        summarizer: Summarizer | None = None,
    ) -> None:
        self._lc_helper = LCSummarizationMiddleware(
            model=model,
            trigger=trigger,
            keep=keep,
            token_counter=token_counter,
            summary_prompt=summary_prompt,
            trim_tokens_to_summarize=trim_tokens_to_summarize,
            summarizer=summarizer,
        )
        self._counter_accepts_tools = _token_counter_accepts_tools(self.token_counter)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | ExtendedModelResponse:
        effective_messages = self._get_effective_messages(request)
        effective_request = request.override(messages=effective_messages)

        total_tokens = self._count_tokens(
            effective_messages,
            request.system_message,
            request.tools,
        )
        if not self._should_summarize(effective_messages, total_tokens):
            return handler(effective_request)

        effective_cutoff = self._determine_cutoff_index(effective_messages)
        if effective_cutoff <= 0:
            return handler(effective_request)

        older_messages, kept_messages = self._partition_messages(
            effective_messages,
            effective_cutoff,
        )
        summary = self._create_summary(older_messages)
        summary_message = self._build_new_messages_with_path(
            summary,
            file_path=None,
        )[0]

        state_messages = request.state["messages"]
        previous_event = request.state.get(SUMMARIZATION_EVENT_KEY)
        state_cutoff = self._compute_state_cutoff(
            previous_event,
            effective_cutoff,
            state_messages,
        )
        event: SummarizationEvent = {
            "cutoff_index": state_cutoff,
            "cutoff_message_id": _cutoff_message_id(state_messages, state_cutoff),
            "summary_message": summary_message,
            "file_path": None,
            "created_at_index": len(request.messages),
        }

        summarized_messages = [
            summary_message,
            *map(_drop_bound_reasoning, kept_messages),
        ]
        response = handler(request.override(messages=summarized_messages))
        return ExtendedModelResponse(
            model_response=response,
            command=Command(update={SUMMARIZATION_EVENT_KEY: event}),
        )

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        effective_messages = self._get_effective_messages(request)
        effective_request = request.override(messages=effective_messages)

        total_tokens = self._count_tokens(
            effective_messages,
            request.system_message,
            request.tools,
        )
        if not self._should_summarize(effective_messages, total_tokens):
            return await handler(effective_request)

        effective_cutoff = self._determine_cutoff_index(effective_messages)
        if effective_cutoff <= 0:
            return await handler(effective_request)

        older_messages, kept_messages = self._partition_messages(
            effective_messages,
            effective_cutoff,
        )
        summary = await self._acreate_summary(older_messages)
        summary_message = self._build_new_messages_with_path(
            summary,
            file_path=None,
        )[0]

        state_messages = request.state["messages"]
        previous_event = request.state.get(SUMMARIZATION_EVENT_KEY)
        state_cutoff = self._compute_state_cutoff(
            previous_event,
            effective_cutoff,
            state_messages,
        )
        event: SummarizationEvent = {
            "cutoff_index": state_cutoff,
            "cutoff_message_id": _cutoff_message_id(state_messages, state_cutoff),
            "summary_message": summary_message,
            "file_path": None,
            "created_at_index": len(request.messages),
        }

        summarized_messages = [
            summary_message,
            *map(_drop_bound_reasoning, kept_messages),
        ]
        response = await handler(request.override(messages=summarized_messages))
        return ExtendedModelResponse(
            model_response=response,
            command=Command(update={SUMMARIZATION_EVENT_KEY: event}),
        )

    @property
    def token_counter(self) -> TokenCounter:
        return self._lc_helper.token_counter

    def _get_profile_limits(self) -> int | None:
        return self._lc_helper._get_profile_limits()

    def _should_summarize(
        self,
        messages: list[AnyMessage],
        total_tokens: int,
    ) -> bool:
        return self._lc_helper._should_summarize(
            messages,
            total_tokens,
        )

    def _get_effective_messages(self, request) -> list[AnyMessage]:
        event = request.state.get(SUMMARIZATION_EVENT_KEY)

        return self._apply_event_to_messages(
            request.messages,
            event,
        )

    @staticmethod
    def _apply_event_to_messages(
        messages: list[AnyMessage],
        event: SummarizationEvent | None,
    ) -> list[AnyMessage]:

        if event is None:
            return list(messages)

        try:
            summary_msg = event["summary_message"]
            stored_cutoff = event["cutoff_index"]
        except (KeyError, TypeError) as exc:
            logger.warning(
                "Malformed _summarization_event (missing keys): %s",
                exc,
            )
            return list(messages)

        cutoff_idx = _resolve_cutoff_index(messages, event)

        if cutoff_idx > len(messages):
            logger.warning(
                "Summarization cutoff_index %d exceeds message count %d",
                cutoff_idx,
                len(messages),
            )
            return [summary_msg]

        kept_from = event.get("created_at_index")

        if not isinstance(kept_from, int):
            kept_from = cutoff_idx
        elif isinstance(stored_cutoff, int):
            kept_from += cutoff_idx - stored_cutoff

        result: list[AnyMessage] = [summary_msg]

        for index, message in enumerate(
            messages[cutoff_idx:],
            start=cutoff_idx,
        ):
            result.append(
                _drop_bound_reasoning(message) if index < kept_from else message
            )

        return result

    def _determine_cutoff_index(
        self,
        messages: list[AnyMessage],
    ) -> int:
        return self._lc_helper._determine_cutoff_index(messages)

    def _partition_messages(
        self,
        conversation_messages: list[AnyMessage],
        cutoff_index: int,
    ) -> tuple[list[AnyMessage], list[AnyMessage]]:
        return self._lc_helper._partition_messages(
            conversation_messages,
            cutoff_index,
        )

    def _create_summary(
        self,
        messages_to_summarize: list[AnyMessage],
    ) -> str:
        return self._lc_helper._create_summary(messages_to_summarize)

    async def _acreate_summary(
        self,
        messages_to_summarize: list[AnyMessage],
    ) -> str:
        return await self._lc_helper._acreate_summary(messages_to_summarize)

    def _build_new_messages_with_path(
        self,
        summary: str,
        file_path: str | None,
    ) -> list[AnyMessage]:
        if file_path is not None:
            content = f"""\
        You are in the middle of a conversation that has been summarized.

        The full conversation history has been saved to {file_path} should you need to refer back to it for details.

        A condensed summary follows:

        <summary>
        {summary}
        </summary>"""
        else:
            content = f"Here is a summary of the conversation to date:\n\n{summary}"

        return [
            add_notification_metadata(
                HumanMessage(content=content),
                source="summarization",
            )
        ]

    @staticmethod
    def _compute_state_cutoff(
        event: SummarizationEvent | None,
        effective_cutoff: int,
        messages: list[AnyMessage] | None = None,
    ) -> int:
        if event is None:
            return effective_cutoff

        prior_cutoff = event.get("cutoff_index")

        if not isinstance(prior_cutoff, int):
            logger.warning("Malformed _summarization_event: missing cutoff_index")
            return effective_cutoff

        if messages is not None:
            prior_cutoff = _resolve_cutoff_index(messages, event)

        return prior_cutoff + effective_cutoff - 1

    def _count_tokens(
        self,
        messages: list[AnyMessage],
        system_message: SystemMessage | None,
        tools: list[BaseTool | dict[str, Any]] | None,
    ) -> int:
        counted_messages = (
            [system_message, *messages] if system_message is not None else messages
        )

        if self._counter_accepts_tools is True:
            return self.token_counter(counted_messages, tools=tools)

        if self._counter_accepts_tools is False:
            return self.token_counter(counted_messages)

        try:
            return self.token_counter(counted_messages, tools=tools)
        except TypeError:
            return self.token_counter(counted_messages)


class SummarizationDefaults(TypedDict):
    trigger: ContextSize
    keep: ContextSize


def compute_summarization_defaults(model: BaseChatModel) -> SummarizationDefaults:
    profile = model.profile
    if isinstance(profile, dict) and isinstance(profile.get("max_input_tokens"), int):
        return {
            "trigger": ("fraction", 0.85),
            "keep": ("fraction", 0.10),
        }

    return {
        "trigger": ("tokens", 170_000),
        "keep": ("messages", 6),
    }


def create_summarization_middleware(
    model: BaseChatModel,
) -> _DeepAgentsSummarizationMiddleware:
    defaults = compute_summarization_defaults(model)
    return _DeepAgentsSummarizationMiddleware(
        model=model,
        trigger=defaults["trigger"],
        keep=defaults["keep"],
    )
