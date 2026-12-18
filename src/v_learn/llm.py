"""Shared model setup: OpenAI chat and embedding models, caching and errors."""

from collections.abc import Iterator
from contextlib import contextmanager

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import ValidationError

from v_learn.cache import SQLiteCache
from v_learn.config import Settings
from v_learn.errors import OpenAIRequestError

LLM_CACHE_FILE = "llm-cache.sqlite"

# Retry a chain when the model's answer doesn't fit the expected schema: a second
# attempt usually succeeds. Network and rate-limit errors are already retried by
# the OpenAI client itself, and bad API keys shouldn't be retried at all.
_RETRYABLE = (OutputParserException, ValidationError)
_MAX_ATTEMPTS = 3


def make_chat_model(settings: Settings) -> BaseChatModel:
    """The OpenAI chat model, with responses cached on disk unless disabled."""
    cache = (
        SQLiteCache(settings.cache_dir / LLM_CACHE_FILE)
        if settings.cache_dir is not None
        else None
    )
    return ChatOpenAI(model=settings.chat_model, cache=cache)


def make_embeddings(settings: Settings) -> Embeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def with_parse_retry[In, Out](chain: Runnable[In, Out]) -> Runnable[In, Out]:
    """Retry `chain` when the model returns output that fails validation."""
    return chain.with_retry(
        retry_if_exception_type=_RETRYABLE,
        stop_after_attempt=_MAX_ATTEMPTS,
        wait_exponential_jitter=False,
    )


@contextmanager
def openai_errors() -> Iterator[None]:
    """Turn OpenAI client errors into `OpenAIRequestError` with a clear message."""
    try:
        yield
    except openai.AuthenticationError as exc:
        raise OpenAIRequestError(
            "OpenAI rejected the API key. Check OPENAI_API_KEY."
        ) from exc
    except openai.NotFoundError as exc:
        raise OpenAIRequestError(
            "OpenAI could not find the requested model. Check --model or "
            "V_LEARN_CHAT_MODEL."
        ) from exc
    except openai.RateLimitError as exc:
        raise OpenAIRequestError(
            "OpenAI rate limit or quota reached. Wait a moment or check your billing."
        ) from exc
    except openai.APIConnectionError as exc:
        raise OpenAIRequestError(
            "Could not connect to OpenAI. Check your network."
        ) from exc
    except openai.OpenAIError as exc:
        raise OpenAIRequestError(f"OpenAI request failed: {exc}") from exc
