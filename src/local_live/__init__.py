"""Local backend (parakeet STT, any OpenAI compatible LLM, an external TTS), picked with backend in config/gabriel.yml."""

from .session import LocalLiveSession

__all__ = ["LocalLiveSession"]
