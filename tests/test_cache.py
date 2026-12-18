from pathlib import Path

from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, Generation

from v_learn.cache import SQLiteCache


def test_lookup_misses_until_updated(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.sqlite")

    assert cache.lookup("prompt", "model") is None

    cache.update("prompt", "model", [ChatGeneration(message=AIMessage("hi"))])
    [generation] = cache.lookup("prompt", "model") or []

    assert isinstance(generation, ChatGeneration)
    assert generation.message.content == "hi"
    assert cache.lookup("prompt", "other model") is None


def test_round_trips_tool_calls_and_plain_generations(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.sqlite")
    message = AIMessage(
        "", tool_calls=[{"name": "Quiz", "args": {"n": 1}, "id": "call_1"}]
    )

    cache.update("a", "m", [ChatGeneration(message=message)])
    cache.update("b", "m", [Generation(text="plain")])

    assert cache.lookup("a", "m")[0].message.tool_calls[0]["args"] == {"n": 1}
    assert cache.lookup("b", "m")[0].text == "plain"


def test_clear_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "cache.sqlite"
    SQLiteCache(path).update("p", "m", [Generation(text="saved")])

    reopened = SQLiteCache(path)
    assert reopened.lookup("p", "m")[0].text == "saved"

    reopened.clear()
    assert reopened.lookup("p", "m") is None


def test_model_reuses_cached_response(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "cache.sqlite")
    # Without a cache this model would answer "first", then "second".
    model = FakeListChatModel(responses=["first", "second"], cache=cache)

    assert model.invoke("question").content == "first"
    assert model.invoke("question").content == "first"
    assert model.invoke("another question").content == "second"
