"""A small SQLite cache for LLM responses.

LangChain models accept any `BaseCache` through their `cache` field. When the same
prompt is sent to the same model again, the saved response is returned instead
of calling the API, so re-running v-learn on a video costs nothing.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from langchain_core.caches import BaseCache
from langchain_core.messages import message_to_dict, messages_from_dict
from langchain_core.outputs import ChatGeneration, Generation


class SQLiteCache(BaseCache):
    """Stores chat model responses in a SQLite file, keyed by prompt and model."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " prompt TEXT NOT NULL, llm TEXT NOT NULL, generations TEXT NOT NULL,"
                " PRIMARY KEY (prompt, llm))"
            )

    def lookup(self, prompt: str, llm_string: str) -> list[Generation] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT generations FROM responses WHERE prompt = ? AND llm = ?",
                (prompt, llm_string),
            ).fetchone()
        if row is None:
            return None
        return [_load_generation(item) for item in json.loads(row[0])]

    def update(
        self, prompt: str, llm_string: str, return_val: Sequence[Generation]
    ) -> None:
        generations = json.dumps(
            [_dump_generation(generation) for generation in return_val], default=str
        )
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                (prompt, llm_string, generations),
            )

    def clear(self, **kwargs: Any) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM responses")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A new connection per call: batch() runs requests in several threads.
        # `with connection` commits on success; closing() then closes it.
        with (
            closing(sqlite3.connect(self._path, timeout=30)) as connection,
            connection,
        ):
            yield connection


def _dump_generation(generation: Generation) -> dict[str, Any]:
    if isinstance(generation, ChatGeneration):
        return {"message": message_to_dict(generation.message)}
    return {"text": generation.text}


def _load_generation(data: dict[str, Any]) -> Generation:
    if "message" in data:
        return ChatGeneration(message=messages_from_dict([data["message"]])[0])
    return Generation(text=data["text"])
