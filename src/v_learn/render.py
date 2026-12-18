"""Turn a learning pack into Markdown, with timestamps that link into the video."""

import re
import unicodedata

from v_learn.pack import LearningPack
from v_learn.youtube import format_timestamp, parse_timestamp, video_url

# A [mm:ss] or [h:mm:ss] citation, or a range like [03:30-04:10], that isn't
# already a Markdown link. Ranges (hyphen or en dash) link to where they start.
_TIME = r"\d{1,2}:\d{2}(?::\d{2})?"
_CITATION = re.compile(rf"\[({_TIME})(\s*[-\u2013]\s*{_TIME})?\](?!\()")
_OPTION_LETTERS = "ABCDEFGH"


def timestamp_link(video_id: str, timestamp: str) -> str:
    """`[03:30](https://youtu.be/<id>?t=210)`, or the bare text if it isn't a time."""
    seconds = parse_timestamp(timestamp)
    if seconds is None:
        return timestamp
    return f"[{format_timestamp(seconds)}]({video_url(video_id, seconds)})"


def link_timestamps(text: str, video_id: str) -> str:
    """Turn every `[mm:ss]` citation in `text` into a link to that moment."""

    def link(match: re.Match[str]) -> str:
        start, rest = match.group(1), match.group(2) or ""
        seconds = parse_timestamp(start)
        if seconds is None:
            return match.group(0)
        return f"[{start}{rest}]({video_url(video_id, seconds)})"

    return _CITATION.sub(link, text)


def option_letter(index: int) -> str:
    return _OPTION_LETTERS[index]


def render_markdown(pack: LearningPack) -> str:
    """The full learning pack as one Markdown document."""

    def link(timestamp: str) -> str:
        return timestamp_link(pack.video_id, timestamp)

    lines = [
        f"# {pack.title}",
        "",
        f"[Watch on YouTube]({video_url(pack.video_id)}) · "
        f"{format_timestamp(pack.duration)} · notes by v-learn ({pack.model})",
        "",
        "## Summary",
        "",
        link_timestamps(pack.summary.strip(), pack.video_id),
        "",
        "## Key takeaways",
        "",
        *(f"- {kp.point} ({link(kp.timestamp)})" for kp in pack.takeaways),
        "",
        "## Chapters",
        "",
        *(
            f"- {link(ch.timestamp)} **{ch.title}**: {ch.summary}"
            for ch in pack.chapters
        ),
        "",
        "## Glossary",
        "",
        *(
            f"- **{term.term}**: {term.definition} ({link(term.timestamp)})"
            for term in pack.terms
        ),
        "",
        "## Flashcards",
        "",
        "Click a question to reveal the answer.",
        "",
    ]
    for card in pack.flashcards:
        lines += _details(card.question, card.answer)

    lines += ["## Quiz", "", "Or run `v-learn quiz` to take it interactively.", ""]
    for number, q in enumerate(pack.quiz, start=1):
        lines += [f"**{number}. {q.question}**", ""]
        if q.kind == "multiple_choice":
            lines += [f"- {option_letter(i)}) {opt}" for i, opt in enumerate(q.options)]
            lines.append("")
            answer = f"{option_letter(q.correct_option or 0)}) {q.answer}"
        else:
            answer = q.answer
        lines += _details(
            "Answer", f"{answer}<br>{q.explanation} ({link(q.timestamp)})"
        )
    return "\n".join(lines).rstrip() + "\n"


def slugify(text: str) -> str:
    """A safe file name from a title: `What is RAG?` → `what-is-rag`."""
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:80].rstrip("-")


def _details(summary: str, body: str) -> list[str]:
    """A collapsible block: works on GitHub, in Obsidian and most Markdown apps."""
    return [
        "<details>",
        f"<summary>{summary}</summary>",
        "",
        body,
        "",
        "</details>",
        "",
    ]
