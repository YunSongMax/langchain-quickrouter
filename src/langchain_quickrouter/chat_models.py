"""LangChain chat model for QuickRouter's Chat Completions API."""

from typing import Literal, TypeAlias, get_args

from langchain_core.utils import from_env, secret_from_env
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, field_validator

_KnownModel: TypeAlias = Literal[
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "claude-opus-5-5",
    "claude-fable-5-2",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "deepseek-v4.1-flash",
    "deepseek-v4-pro",
    "grok-4.7",
]
QuickRouterModel: TypeAlias = _KnownModel | str
QUICKROUTER_MODELS: tuple[_KnownModel, ...] = get_args(_KnownModel)

_BASE_URL = "https://api.quickrouter.ai/v1"
_API_KEY_ENV = "QUICKROUTER_API_KEY"
_API_KEY_ERROR = "Set QUICKROUTER_API_KEY or pass a nonempty api_key."


class ChatQuickRouter(ChatOpenAI):
    """Call a QuickRouter chat model with LangChain's standard chat interface."""

    model_config = ConfigDict(hide_input_in_errors=True)

    model_name: QuickRouterModel = Field(default="claude-sonnet-5-5", alias="model")
    openai_api_base: str = Field(
        alias="base_url",
        default_factory=from_env("QUICKROUTER_API_BASE", default=_BASE_URL),
        validate_default=True,
    )
    openai_api_key: SecretStr = Field(
        alias="api_key",
        default_factory=secret_from_env(_API_KEY_ENV, error_message=_API_KEY_ERROR),
        repr=False,
        exclude=True,
        validate_default=True,
    )
    use_responses_api: Literal[False] = False

    @field_validator("openai_api_key")
    @classmethod
    def _check_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError(_API_KEY_ERROR)
        return value

    @field_validator("openai_api_base")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Set QUICKROUTER_API_BASE or pass a nonempty base_url.")
        return value

    @property
    def _llm_type(self) -> str:
        return "quickrouter-chat"

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return False
