from pathlib import Path

import pytest

from v_learn.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_LANGUAGES,
    DEFAULT_TOP_K,
    Settings,
    default_cache_dir,
    require_openai_api_key,
)
from v_learn.errors import MissingApiKeyError


def test_from_env_uses_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("V_LEARN_CHAT_MODEL", raising=False)

    settings = Settings.from_env()

    assert settings.chat_model == DEFAULT_CHAT_MODEL
    assert settings.top_k == DEFAULT_TOP_K
    assert settings.languages == DEFAULT_LANGUAGES


def test_from_env_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("V_LEARN_CHAT_MODEL", "env-model")

    assert Settings.from_env().chat_model == "env-model"


def test_explicit_arguments_override_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("V_LEARN_CHAT_MODEL", "env-model")

    settings = Settings.from_env(chat_model="cli-model", top_k=2, languages=["de"])

    assert settings.chat_model == "cli-model"
    assert settings.top_k == 2
    assert settings.languages == ("de",)


def test_require_openai_api_key_raises_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingApiKeyError):
        require_openai_api_key()


def test_cache_dir_comes_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("V_LEARN_CACHE_DIR", str(tmp_path))

    assert Settings.from_env().cache_dir == tmp_path
    assert Settings.from_env(use_cache=False).cache_dir is None


def test_cache_dir_defaults_to_xdg_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("V_LEARN_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    assert default_cache_dir() == tmp_path / "v-learn"
