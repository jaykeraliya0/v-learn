"""Exceptions raised by v-learn.

Every error meant to be shown to the user inherits from `VLearnError`, so the CLI
can catch that one class and print a friendly message instead of a traceback.
"""


class VLearnError(Exception):
    """Base class for all expected v-learn errors."""


class InvalidVideoUrlError(VLearnError):
    """The given text is not a recognizable YouTube URL or video ID."""

    def __init__(self, url: str) -> None:
        super().__init__(f"Could not find a YouTube video ID in {url!r}.")
        self.url = url


class TranscriptUnavailableError(VLearnError):
    """The video's transcript could not be fetched."""


class MissingApiKeyError(VLearnError):
    """No OpenAI API key is configured."""


class OpenAIRequestError(VLearnError):
    """A request to the OpenAI API failed."""
