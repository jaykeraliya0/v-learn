from tests.fakes import VIDEO_ID, make_pack
from v_learn.render import link_timestamps, render_markdown, slugify, timestamp_link


def test_timestamp_link() -> None:
    assert (
        timestamp_link(VIDEO_ID, "3:30")
        == f"[03:30](https://youtu.be/{VIDEO_ID}?t=210)"
    )
    assert timestamp_link(VIDEO_ID, "later") == "later"


def test_link_timestamps_links_citations_only() -> None:
    text = "See [03:30] and [1:02:05], not [note] or [00:10](already-linked)."

    assert link_timestamps(text, VIDEO_ID) == (
        f"See [03:30](https://youtu.be/{VIDEO_ID}?t=210) and "
        f"[1:02:05](https://youtu.be/{VIDEO_ID}?t=3725), "
        "not [note] or [00:10](already-linked)."
    )


def test_render_markdown_has_every_section() -> None:
    markdown = render_markdown(make_pack())

    for heading in (
        "# All About RAG",
        "## Summary",
        "## Key takeaways",
        "## Chapters",
        "## Glossary",
        "## Flashcards",
        "## Quiz",
    ):
        assert f"\n{heading}\n" in f"\n{markdown}"
    assert f"[Watch on YouTube](https://youtu.be/{VIDEO_ID})" in markdown
    assert f"A talk about RAG [01:30](https://youtu.be/{VIDEO_ID}?t=90)." in markdown
    assert f"- [00:00](https://youtu.be/{VIDEO_ID}?t=0) **Intro**: Hello." in markdown
    assert "- B) Retrieval-augmented generation" in markdown
    assert "B) Retrieval-augmented generation<br>" in markdown


def test_slugify() -> None:
    assert slugify("What is RAG? (Part 2) — Café") == "what-is-rag-part-2-cafe"
    assert slugify("日本語") == ""


def test_link_timestamps_links_ranges_to_their_start() -> None:
    assert link_timestamps("Said [25:29\u201326:29].", VIDEO_ID) == (
        f"Said [25:29\u201326:29](https://youtu.be/{VIDEO_ID}?t=1529)."
    )
