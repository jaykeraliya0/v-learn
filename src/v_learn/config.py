"""Runtime settings, read from command-line options and environment variables."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from v_learn.errors import MissingApiKeyError

OPENAI_API_KEY_ENV_VAR = "OPENAI_API_KEY"
CHAT_MODEL_ENV_VAR = "V_LEARN_CHAT_MODEL"
EMBEDDING_MODEL_ENV_VAR = "V_LEARN_EMBEDDING_MODEL"
CACHE_DIR_ENV_VAR = "V_LEARN_CACHE_DIR"

DEFAULT_CHAT_MODEL = "gpt-6-luna"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TOP_K = 4
DEFAULT_LANGUAGES: tuple[str, ...] = ("en",)
DEFAULT_MAX_CONCURRENCY = 5


def default_cache_dir() -> Path:
    """`$V_LEARN_CACHE_DIR`, else `$XDG_CACHE_HOME/v-learn`, else `~/.cache/v-learn`."""
    if path := os.getenv(CACHE_DIR_ENV_VAR):
        return Path(path).expanduser()
    base = os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "v-learn"


@dataclass(frozen=True, slots=True)
class Settings:
    """Options that control how videos are fetched and processed."""

    chat_model: str = DEFAULT_CHAT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    top_k: int = DEFAULT_TOP_K
    languages: tuple[str, ...] = DEFAULT_LANGUAGES
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    # Where saved learning packs and the LLM response cache live. None disables
    # both, which is what tests use.
    cache_dir: Path | None = None

    @classmethod
    def from_env(
        cls,
        *,
        chat_model: str | None = None,
        top_k: int | None = None,
        languages: Sequence[str] | None = None,
        use_cache: bool = True,
    ) -> Self:
        """Build settings from arguments, then env vars, then defaults."""
        return cls(
            chat_model=chat_model
            or os.getenv(CHAT_MODEL_ENV_VAR)
            or DEFAULT_CHAT_MODEL,
            embedding_model=os.getenv(EMBEDDING_MODEL_ENV_VAR)
            or DEFAULT_EMBEDDING_MODEL,
            top_k=top_k if top_k is not None else DEFAULT_TOP_K,
            languages=tuple(languages) if languages else DEFAULT_LANGUAGES,
            cache_dir=default_cache_dir() if use_cache else None,
        )


def require_openai_api_key() -> None:
    """Raise `MissingApiKeyError` unless an OpenAI API key is set."""
    if not os.getenv(OPENAI_API_KEY_ENV_VAR):
        raise MissingApiKeyError(
            f"{OPENAI_API_KEY_ENV_VAR} is not set. Add it to a .env file in the "
            f"current folder or export it in your shell."
        )
