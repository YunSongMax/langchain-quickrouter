import asyncio
import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import openai
import pytest
from langchain_core.load.dump import dumpd
from langchain_core.messages import AIMessage
from pydantic import BaseModel, SecretStr, ValidationError

from langchain_quickrouter import QUICKROUTER_MODELS, ChatQuickRouter, QuickRouterModel

BASE_URL = "https://api.quickrouter.ai/v1"
MODEL = "claude-sonnet-5-5"
FIXTURE_KEY = "local-mock-quickrouter-credential"


class Weather(BaseModel):
    """Look up weather by city."""

    city: str


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        "OPENAI_API_KEY",
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "OPENAI_PROXY",
        "QUICKROUTER_API_BASE",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("QUICKROUTER_API_KEY", FIXTURE_KEY)


@pytest.fixture
def mock_chat() -> Iterator[Callable[..., tuple[ChatQuickRouter, list[httpx.Request]]]]:
    clients: list[tuple[httpx.Client, httpx.AsyncClient]] = []

    def create(
        responses: list[httpx.Response], **kwargs: Any
    ) -> tuple[ChatQuickRouter, list[httpx.Request]]:
        requests: list[httpx.Request] = []
        replies = iter(responses)

        def send(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return next(replies)

        sync = httpx.Client(transport=httpx.MockTransport(send))
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(send))
        clients.append((sync, async_client))
        return (
            ChatQuickRouter(http_client=sync, http_async_client=async_client, **kwargs),
            requests,
        )

    yield create
    for client, async_client in clients:
        client.close()
        asyncio.run(async_client.aclose())


def completion(
    message: dict[str, Any] | None = None, finish_reason: str = "stop"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-quickrouter-test",
            "object": "chat.completion",
            "created": 1_800_000_000,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": message or {"role": "assistant", "content": "Hello!"},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    )


def test_default_config_and_env_key(mock_chat: Callable) -> None:
    chat, requests = mock_chat([completion()], max_retries=0)
    message = chat.invoke("Say hello.")

    assert isinstance(message, AIMessage)
    assert chat.model_name == MODEL
    assert chat._llm_type == "quickrouter-chat"
    assert isinstance(chat.openai_api_key, SecretStr)
    assert len(requests) == 1
    assert str(requests[0].url) == f"{BASE_URL}/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {FIXTURE_KEY}"
    assert json.loads(requests[0].content) == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "stream": False,
    }
    assert message.content == "Hello!"
    assert message.usage_metadata is not None
    assert message.usage_metadata["total_tokens"] == 4


def test_quickrouter_base_env_precedes_openai_env(
    mock_chat: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUICKROUTER_API_BASE", "https://router.example/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://unused.example/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unused-other.example/v1")
    chat, requests = mock_chat([completion()])
    chat.invoke("Hi")
    assert str(requests[0].url) == "https://router.example/v1/chat/completions"


def test_explicit_config_wins_and_passes_custom_model(
    mock_chat: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUICKROUTER_API_BASE", "https://unused.example/v1")
    model: QuickRouterModel = "vendor/custom-model"
    chat, requests = mock_chat(
        [completion()],
        base_url="https://explicit.example/v1/",
        api_key="explicit-placeholder",
        model=model,
    )
    chat.invoke("Hi")
    assert str(requests[0].url) == "https://explicit.example/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer explicit-placeholder"
    assert json.loads(requests[0].content)["model"] == model
    assert len(QUICKROUTER_MODELS) == len(set(QUICKROUTER_MODELS)) == 13


def test_no_openai_credential_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUICKROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-unused-placeholder")
    with pytest.raises(ValueError, match="QUICKROUTER_API_KEY"):
        ChatQuickRouter()


@pytest.mark.parametrize("api_key", ["", "   "])
def test_rejects_blank_credential(api_key: str) -> None:
    with pytest.raises(ValidationError, match="api_key"):
        ChatQuickRouter(api_key=api_key)


def test_secret_is_hidden_by_repr_and_serialization() -> None:
    chat = ChatQuickRouter(api_key=FIXTURE_KEY)
    assert isinstance(chat.openai_api_key, SecretStr)
    assert str(chat.openai_api_key) == "**********"
    assert FIXTURE_KEY not in repr(chat)
    assert FIXTURE_KEY not in chat.model_dump_json()
    assert FIXTURE_KEY not in json.dumps(dumpd(chat))
    with pytest.raises(ValidationError) as exc:
        ChatQuickRouter(api_key=FIXTURE_KEY, n=0)
    assert FIXTURE_KEY not in str(exc.value)


def test_ainvoke_uses_async_transport(mock_chat: Callable) -> None:
    chat, requests = mock_chat([completion()], api_key=SecretStr(FIXTURE_KEY))
    result = asyncio.run(chat.ainvoke("Hi"))
    assert result.content == "Hello!"
    assert len(requests) == 1
    assert requests[0].url.path == "/v1/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {FIXTURE_KEY}"


def test_stream_yields_separate_text_chunks(mock_chat: Callable) -> None:
    events = [
        {"delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None},
        {"delta": {"content": "lo!"}, "finish_reason": None},
        {"delta": {}, "finish_reason": "stop"},
    ]
    data = []
    for event in events:
        chunk = {
            "id": "chatcmpl-quickrouter-stream",
            "object": "chat.completion.chunk",
            "created": 1_800_000_000,
            "model": MODEL,
            "choices": [{"index": 0, **event}],
        }
        data.append(json.dumps(chunk))
    event_stream = "".join(f"data: {event}\n\n" for event in [*data, "[DONE]"])
    chat, requests = mock_chat(
        [
            httpx.Response(
                200, text=event_stream, headers={"content-type": "text/event-stream"}
            )
        ]
    )
    chunks = [chunk.content for chunk in chat.stream("Hi") if chunk.content]
    assert chunks == ["Hel", "lo!"]
    assert json.loads(requests[0].content)["stream"] is True


def test_bind_tools_serializes_schema_and_decodes_tool_call(
    mock_chat: Callable,
) -> None:
    chat, requests = mock_chat(
        [
            completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {
                                "name": "Weather",
                                "arguments": '{"city":"Oslo"}',
                            },
                        }
                    ],
                },
                finish_reason="tool_calls",
            )
        ]
    )
    result = chat.bind_tools([Weather], tool_choice="Weather").invoke(
        "Get Oslo weather"
    )
    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/chat/completions"
    assert payload["tools"][0]["function"]["parameters"]["required"] == ["city"]
    assert payload["tool_choice"]["function"]["name"] == "Weather"
    assert result.tool_calls[0]["args"] == {"city": "Oslo"}


def test_structured_output_uses_chat_completions_json_schema(
    mock_chat: Callable,
) -> None:
    chat, requests = mock_chat(
        [completion({"role": "assistant", "content": '{"city":"Oslo"}'})],
        model="gemini-4-carbon",
    )
    result = chat.with_structured_output(Weather, method="json_schema").invoke(
        "City Oslo"
    )
    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/chat/completions"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["schema"]["required"] == ["city"]
    assert result == Weather(city="Oslo")


def test_401_keeps_upstream_status_and_body(mock_chat: Callable) -> None:
    error_body = {
        "error": {
            "message": "Invalid credential",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }
    chat, requests = mock_chat([httpx.Response(401, json=error_body)], max_retries=0)
    with pytest.raises(openai.AuthenticationError) as exc:
        chat.invoke("Hi")
    assert exc.value.status_code == 401
    assert exc.value.response.json() == error_body
    assert len(requests) == 1
