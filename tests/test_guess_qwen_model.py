import pytest

from kirara_ai.llm.model_types import EmbeddingModelAbility, LLMAbility, ModelType
from kirara_ai.plugins.llm_preset_adapters.utils import guess_qwen_model


@pytest.mark.parametrize(
    "model_id,expected",
    [
        (
            "text-embedding-v3",
            (
                ModelType.Embedding,
                EmbeddingModelAbility.TextEmbedding.value | EmbeddingModelAbility.Batch.value,
            ),
        ),
        (
            "multimodal-embedding-v1",
            (
                ModelType.Embedding,
                EmbeddingModelAbility.TextEmbedding.value
                | EmbeddingModelAbility.ImageEmbedding.value
                | EmbeddingModelAbility.AudioEmbedding.value
                | EmbeddingModelAbility.VideoEmbedding.value
                | EmbeddingModelAbility.Batch.value,
            ),
        ),
        (
            "qwen-vl-max",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.ImageInput.value),
        ),
        (
            "qwen2.5-vl-72b-instruct",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.ImageInput.value),
        ),
        (
            "qvq-72b-preview",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.ImageInput.value),
        ),
        ("deepseek-vl-7b", None),
        (
            "qwen-audio-turbo",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.AudioInput.value),
        ),
        (
            "qwen-omni-turbo",
            (
                ModelType.LLM,
                LLMAbility.TextChat.value
                | LLMAbility.ImageInput.value
                | LLMAbility.AudioInput.value
                | LLMAbility.AudioOutput.value,
            ),
        ),
        (
            "qwen-max",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.FunctionCalling.value),
        ),
        (
            "Qwen2.5-72B-Instruct",
            (ModelType.LLM, LLMAbility.TextChat.value | LLMAbility.FunctionCalling.value),
        ),
        ("gpt-4o", None),
        ("unknown-model", None),
    ],
)
def test_guess_qwen_model(model_id: str, expected: tuple[ModelType, int] | None) -> None:
    assert guess_qwen_model(model_id) == expected
