import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from kirara_ai.im.sender import ChatSender
from kirara_ai.ioc.container import DependencyContainer
from kirara_ai.llm.format.message import LLMChatMessage, LLMChatTextContent, LLMToolCallContent
from kirara_ai.llm.format.request import LLMChatRequest
from kirara_ai.llm.format.tool import LLMToolResultContent, TextContent
from kirara_ai.llm.model_types import LLMAbility
from kirara_ai.media.manager import MediaManager
from kirara_ai.memory.composes import DefaultMemoryComposer, MultiElementDecomposer
from kirara_ai.memory.persistences.file_persistence import FileMemoryPersistence
from kirara_ai.plugins.llm_preset_adapters.minimax_adapter import MinimaxAdapter, MinimaxConfig
from kirara_ai.plugins.llm_preset_adapters.openai_adapter import OpenAIAdapter, OpenAIConfig
from kirara_ai.tracing.llm_tracer import LLMTracer


def chat_adapter(
    config: OpenAIConfig, mock_media_manager: MediaManager, mock_tracer: LLMTracer,
) -> MinimaxAdapter | OpenAIAdapter:
    adapter = MinimaxAdapter(config) if isinstance(config, MinimaxConfig) else OpenAIAdapter(config)
    adapter.backend_name = "test"
    adapter.media_manager = mock_media_manager
    adapter.tracer = mock_tracer
    return adapter


def completion(**message: object) -> Mock:
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"role": "assistant", **message}}]}
    return response


def test_config_schema() -> None:
    field = MinimaxConfig.model_json_schema()["properties"]["reasoning_effort"]
    assert field["enum"] == ["low", "medium", "high", "xhigh", "max"]
    assert field["default"] == "max"
    assert MinimaxConfig(api_key="test").api_base == "https://api.minimax.cn/v1"
    with pytest.raises(ValidationError):
        MinimaxConfig(api_key="test", reasoning_effort="none")


@pytest.mark.parametrize("model", ["MiniMax-M4", "MiniMax-M3.1-Flash"])
@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
def test_effort_payload(
    model: str, effort: str | None, mock_media_manager: MediaManager, mock_tracer: LLMTracer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MinimaxConfig(api_key="test", api_base="https://example.com/v1",
                           **({"reasoning_effort": effort} if effort else {}))
    adapter = chat_adapter(config, mock_media_manager, mock_tracer)
    post = Mock(return_value=completion(content="42"))
    monkeypatch.setattr("requests.post", post)
    request = LLMChatRequest(model=model, messages=[
        LLMChatMessage(role="user", content=[LLMChatTextContent(text="6 * 7?")]),
    ])
    assert adapter.chat(request).message.content[0].text == "42"
    assert post.call_args.args == ("https://example.com/v1/chat/completions",)
    payload = post.call_args.kwargs["json"]
    assert payload["reasoning_effort"] == (effort or "max")
    assert "thinking" not in payload


def test_tool_turn_replays_reasoning_once(
    mock_media_manager: MediaManager, mock_tracer: LLMTracer, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    adapter = chat_adapter(MinimaxConfig(api_key="test"), mock_media_manager, mock_tracer)
    calls = [{"id": f"call-{slot}", "type": "function",
              "function": {"name": "lookup_color", "arguments": f'{{"slot": {slot}}}'}}
             for slot in (1, 2)]
    post = Mock(return_value=completion(content="Looking up both.", reasoning_content="Use both slots.",
                                        tool_calls=calls))
    monkeypatch.setattr("requests.post", post)
    assistant = adapter.chat(LLMChatRequest(model="MiniMax-M4")).message
    assert assistant.tool_calls is not None
    assert [call.id for call in assistant.tool_calls] == ["call-1", "call-2"]
    results = LLMChatMessage(role="tool", content=[
        LLMToolResultContent(id=call["id"], name="lookup_color", content=[TextContent(text="blue")])
        for call in calls
    ])
    final = LLMChatMessage(role="assistant", content=[LLMChatTextContent(text="Both are blue.")])
    sender = ChatSender.from_c2c_chat(user_id="test", display_name="Test")
    composer = DefaultMemoryComposer()
    composer.container = DependencyContainer()
    entry = composer.compose(sender, [assistant, results, final])
    storage = FileMemoryPersistence(str(tmp_path))
    storage.save("conversation", [entry])
    restored = MultiElementDecomposer().decompose(storage.load("conversation"))
    history = [msg for msg in restored if isinstance(msg, LLMChatMessage)]
    assert [msg.role for msg in history] == ["assistant", "tool", "tool", "assistant"]
    assert [type(part) for part in history[0].content] == [LLMChatTextContent, LLMToolCallContent, LLMToolCallContent]
    post.return_value = completion(content="blue")
    adapter.chat(LLMChatRequest(model="MiniMax-M4", messages=history))
    wire = post.call_args.kwargs["json"]["messages"]
    assert wire[0] == {"role": "assistant", "content": [{"type": "text", "text": "Looking up both."}],
                       "reasoning_content": "Use both slots.", "tool_calls": calls}
    assert [msg["tool_call_id"] for msg in wire[1:3]] == ["call-1", "call-2"]
    assert wire[3]["content"] == [{"type": "text", "text": "Both are blue."}]

    for other, model in [(adapter, "MiniMax-M3"),
                         (chat_adapter(OpenAIConfig(api_key="test"), mock_media_manager, mock_tracer), "gpt-4o")]:
        other.chat(LLMChatRequest(model=model, messages=history))
        payload = post.call_args.kwargs["json"]
        assert "reasoning_effort" not in payload
        assert "reasoning_content" not in payload["messages"][0]


def test_discovery_uses_the_remote_model_list(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = MinimaxAdapter(MinimaxConfig(api_key="test"))
    remote_ids = ["MiniMax-M3", "MiniMax-M4", "MiniMax-M3.1-Flash"]
    monkeypatch.setattr(adapter, "get_models", AsyncMock(return_value=remote_ids))
    models = asyncio.run(adapter.auto_detect_models())
    assert [m.id for m in models] == remote_ids
    older, m4, flash = models
    assert older.ability == LLMAbility.TextChat.value | LLMAbility.FunctionCalling.value
    assert m4.ability == flash.ability == older.ability | LLMAbility.ImageInput.value
