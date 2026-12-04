from typing import Literal

from pydantic import Field

from kirara_ai.config.global_config import ModelConfig
from kirara_ai.llm.model_types import LLMAbility

from .openai_adapter import OpenAIAdapterChatBase, OpenAIConfig


MULTIMODAL_REASONING_MODELS = {"MiniMax-M4", "MiniMax-M3.1-Flash"}


class MinimaxConfig(OpenAIConfig):
    api_base: str = "https://api.minimax.cn/v1"
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] = Field(
        default="max", description="Thinking depth for MiniMax-M4 and MiniMax-M3.1-Flash",
    )


class MinimaxAdapter(OpenAIAdapterChatBase):
    def __init__(self, config: MinimaxConfig):
        super().__init__(config)
        self.reasoning_effort = config.reasoning_effort

    def _interleaved_reasoning_effort(self, model: str | None) -> str | None:
        return self.reasoning_effort if model in MULTIMODAL_REASONING_MODELS else None

    async def auto_detect_models(self) -> list[ModelConfig]:
        models = await super().auto_detect_models()
        for model in models:
            if model.id in MULTIMODAL_REASONING_MODELS:
                model.ability |= LLMAbility.ImageInput.value
        return models
