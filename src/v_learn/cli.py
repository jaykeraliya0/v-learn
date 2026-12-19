"""Command-line interface for v-learn."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.status import Status
from typer.core import TyperGroup

from v_learn import __version__
from v_learn.config import DEFAULT_CHAT_MODEL, Settings, require_openai_api_key
from v_learn.errors import VLearnError
from v_learn.llm import make_chat_model
from v_learn.pack import (
    NOTES_STEP,
    SECTIONS_STEP,
    LearningPack,
    build_pack,
    load_pack,
    save_pack,
    transcript_parts,
)
from v_learn.qa import VideoQA
from v_learn.quiz import Grader, Result
from v_learn.render import link_timestamps, option_letter, render_markdown, slugify
from v_learn.youtube import (
    Transcript,
    extract_video_id,
    fetch_title,
    fetch_transcript,
    format_timestamp,
    parse_timestamp,
    video_url,
)

DEFAULT_COMMAND = "notes"


class _DefaultCommandGroup(TyperGroup):
    """Lets `v-learn <url>` stand for `v-learn notes <url>`."""

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:
        first = args[0] if args else None
        if first and first not in self.list_commands(ctx) and not first.startswith("-"):
            args = [DEFAULT_COMMAND, *args]
        return super().parse_args(ctx, args)


app = typer.Typer(
    name="v-learn",
    cls=_DefaultCommandGroup,
    help="Turn a YouTube video into notes, flashcards, a quiz and timestamped "
    "answers.\n\n`v-learn <url>` is short for `v-learn notes <url>`.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
error_console = Console(stderr=True)

EXIT_COMMANDS = frozenset({"exit", "quit", ":q"})
VERDICT_STYLES = {
    "correct": "[bold green]Correct.[/bold green]",
    "partly_correct": "[bold yellow]Partly correct.[/bold yellow]",
    "incorrect": "[bold red]Not quite.[/bold red]",
}
STEP_MESSAGES = {
    NOTES_STEP: "Taking notes on {parts} parts of the video...",
    SECTIONS_STEP: "Writing chapters, summary, glossary, flashcards and quiz...",
}

# Reusable argument/option types shared by several commands.
VideoArg = Annotated[
    str, typer.Argument(help="YouTube video URL or 11-character video ID.")
]
ModelOpt = Annotated[
    str | None,
    typer.Option(
        "--model",
        "-m",
        help=f"OpenAI chat model. Default: $V_LEARN_CHAT_MODEL or "
        f"{DEFAULT_CHAT_MODEL}.",
        show_default=False,
    ),
]
TopKOpt = Annotated[
    int | None,
    typer.Option(
        "--top-k",
        "-k",
        min=1,
        help="Number of transcript passages to give the model per question. "
        "Default: 4.",
        show_default=False,
    ),
]
LanguageOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--language",
        "-l",
        help="Transcript language code, e.g. en or de. Repeat for fallbacks. "
        "Default: en.",
        show_default=False,
    ),
]
NoCacheOpt = Annotated[
    bool,
    typer.Option(
        "--no-cache",
        help="Don't reuse or save model responses and learning packs.",
    ),
]


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"v-learn {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Turn a YouTube video into notes, flashcards, a quiz and timestamped answers."""
    # Read OPENAI_API_KEY etc. from a .env file in (or above) the current folder.
    load_dotenv(find_dotenv(usecwd=True))


@app.command()
def notes(
    video: VideoArg,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Folder to save the notes in.",
            file_okay=False,
        ),
    ] = Path("notes"),
    model: ModelOpt = None,
    language: LanguageOpt = None,
    no_cache: NoCacheOpt = False,
) -> None:
    """Build a learning pack and save it as Markdown.

    It has a summary, key takeaways, chapters, a glossary, flashcards and a quiz,
    all with timestamps that link to the right moment in the video.
    """
    settings = Settings.from_env(
        chat_model=model, languages=language, use_cache=not no_cache
    )
    with _exit_on_error():
        require_openai_api_key()
        pack = _build_pack(video, settings)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{slugify(pack.title) or pack.video_id}.md"
    path.write_text(render_markdown(pack), encoding="utf-8")

    console.print(
        f"\n[bold]{escape(pack.title)}[/bold]\n"
        f"{len(pack.chapters)} chapters · {len(pack.takeaways)} takeaways · "
        f"{len(pack.terms)} terms · {len(pack.flashcards)} flashcards · "
        f"{len(pack.quiz)} quiz questions\n"
        f"Saved to [bold]{escape(str(path))}[/bold]"
    )
    console.print(f"[dim]Test yourself: v-learn quiz {pack.video_id}[/dim]")


@app.command()
def quiz(
    video: VideoArg,
    model: ModelOpt = None,
    language: LanguageOpt = None,
    no_cache: NoCacheOpt = False,
) -> None:
    """Take the video's quiz in the terminal; short answers are graded by AI.

    Reuses the learning pack from `v-learn notes` if there is one.
    """
    settings = Settings.from_env(
        chat_model=model, languages=language, use_cache=not no_cache
    )
    with _exit_on_error():
        require_openai_api_key()
        video_id = extract_video_id(video)
        pack = None
        if settings.cache_dir is not None:
            pack = load_pack(settings.cache_dir, video_id)
        if pack is None:
            pack = _build_pack(video_id, settings)
        grader = Grader(make_chat_model(settings))

    console.print(
        f"\n[bold]Quiz: {escape(pack.title)}[/bold] · {len(pack.quiz)} questions\n"
        "[dim]Answer with a letter for multiple choice, or in your own words. "
        "Enter to skip, 'exit' to stop.[/dim]"
    )
    results: list[Result] = []
    for number, question in enumerate(pack.quiz, start=1):
        console.print(f"\n[bold cyan]{number}. {escape(question.question)}[/bold cyan]")
        for index, option in enumerate(question.options):
            console.print(f"   {option_letter(index)}) {escape(option)}")
        try:
            response = console.input("[bold]> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if response.lower() in EXIT_COMMANDS:
            break

        try:
            with console.status("Checking..."):
                result = grader.grade(question, response or "(no answer)")
        except VLearnError as exc:
            _print_error(exc)
            break
        results.append(result)
        console.print(
            f"{VERDICT_STYLES[result.grade.verdict]} {escape(result.grade.feedback)}"
        )

    _print_quiz_score(pack, results)


@app.command()
def ask(
    video: VideoArg,
    question: Annotated[str, typer.Argument(help="The question to ask.")],
    model: ModelOpt = None,
    top_k: TopKOpt = None,
    language: LanguageOpt = None,
    no_cache: NoCacheOpt = False,
) -> None:
    """Ask one question about a video; the answer cites timestamps."""
    settings = Settings.from_env(
        chat_model=model, top_k=top_k, languages=language, use_cache=not no_cache
    )
    with _exit_on_error():
        require_openai_api_key()
        video_qa, video_id = _load_video_qa(video, settings)
        _print_streamed_markdown(video_qa.stream_answer(question), video_id)


@app.command()
def chat(
    video: VideoArg,
    model: ModelOpt = None,
    top_k: TopKOpt = None,
    language: LanguageOpt = None,
    no_cache: NoCacheOpt = False,
) -> None:
    """Have a conversation about a video; follow-up questions work.

    The transcript is processed once, so follow-up questions are fast and cheap.
    """
    settings = Settings.from_env(
        chat_model=model, top_k=top_k, languages=language, use_cache=not no_cache
    )
    with _exit_on_error():
        require_openai_api_key()
        video_qa, video_id = _load_video_qa(video, settings)

    console.print("[dim]Type your question, or 'exit' to quit.[/dim]\n")
    while True:
        try:
            question = console.input("[bold cyan]You >[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            break

        console.print("[bold green]AI >[/bold green]")
        try:
            _print_streamed_markdown(video_qa.stream_answer(question), video_id)
        except VLearnError as exc:
            _print_error(exc)
        except KeyboardInterrupt:
            console.print("\n[dim]Answer interrupted.[/dim]")
        console.print()


@app.command()
def transcript(
    video: VideoArg,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write the transcript to this file instead of printing it.",
            dir_okay=False,
            writable=True,
        ),
    ] = None,
    timestamps: Annotated[
        bool,
        typer.Option("--timestamps", "-t", help="Start each line with its time."),
    ] = False,
    language: LanguageOpt = None,
) -> None:
    """Print a video's transcript. Does not need an OpenAI API key."""
    settings = Settings.from_env(languages=language)
    with _exit_on_error():
        fetched = _fetch_with_status(video, settings)

    if timestamps:
        text = "\n".join(
            f"[{format_timestamp(s.start)}] {s.text}" for s in fetched.segments
        )
    else:
        text = fetched.text

    if output is None:
        console.print(text, markup=False, highlight=False, soft_wrap=True)
    else:
        output.write_text(text + "\n", encoding="utf-8")
        console.print(f"Saved {fetched.word_count:,} words to [bold]{output}[/bold]")


def _fetch_with_status(video: str, settings: Settings) -> Transcript:
    video_id = extract_video_id(video)
    with console.status(f"Fetching transcript for {video_id}..."):
        return fetch_transcript(video_id, settings.languages)


def _fetch_with_title(video: str, settings: Settings) -> tuple[Transcript, str]:
    fetched = _fetch_with_status(video, settings)
    title = fetch_title(fetched.video_id) or fetched.video_id
    console.print(
        f"[bold]{escape(title)}[/bold] [dim]({format_timestamp(fetched.duration)}, "
        f"{fetched.word_count:,} words, {fetched.language_code}) · "
        f"model: {settings.chat_model}[/dim]"
    )
    return fetched, title


def _build_pack(video: str, settings: Settings) -> LearningPack:
    fetched, title = _fetch_with_title(video, settings)
    parts = len(transcript_parts(fetched, title))

    with console.status("Starting...") as status:
        pack = build_pack(
            fetched,
            title,
            make_chat_model(settings),
            model_name=settings.chat_model,
            max_concurrency=settings.max_concurrency,
            on_step=lambda step: _show_step(status, step, parts),
        )
    if settings.cache_dir is not None:
        save_pack(pack, settings.cache_dir)
    return pack


def _show_step(status: Status, step: str, parts: int) -> None:
    status.update(STEP_MESSAGES[step].format(parts=parts))


def _load_video_qa(video: str, settings: Settings) -> tuple[VideoQA, str]:
    fetched, title = _fetch_with_title(video, settings)
    with console.status("Indexing the transcript..."):
        video_qa = VideoQA.from_transcript(fetched, title, settings)
    return video_qa, fetched.video_id


def _print_quiz_score(pack: LearningPack, results: list[Result]) -> None:
    if not results:
        return
    score = sum(result.points for result in results)
    console.print(
        f"\n[bold]Score: {score:g} / {len(results)}[/bold] ({score / len(results):.0%})"
    )
    missed = [r for r in results if r.grade.verdict != "correct"]
    if not missed:
        console.print("Perfect score!")
        return
    console.print("\n[bold]Rewatch these parts:[/bold]")
    for result in missed:
        seconds = parse_timestamp(result.question.timestamp)
        if seconds is None:
            when = "--:--"
        else:
            url = video_url(pack.video_id, seconds)
            when = f"[link={url}]{format_timestamp(seconds)}[/link]"
        console.print(f"  {when}  {escape(result.question.question)}")


def _print_streamed_markdown(chunks: Iterable[str], video_id: str) -> None:
    """Render Markdown live as the model streams it, linking [mm:ss] citations."""
    text = ""
    with Live(
        Markdown(text),
        console=console,
        refresh_per_second=12,
        vertical_overflow="visible",
    ) as live:
        for chunk in chunks:
            text += chunk
            live.update(Markdown(link_timestamps(text, video_id)))


def _print_error(exc: Exception) -> None:
    error_console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")


@contextmanager
def _exit_on_error() -> Iterator[None]:
    """Print expected errors nicely and exit with status 1 instead of crashing."""
    try:
        yield
    except VLearnError as exc:
        _print_error(exc)
        raise typer.Exit(code=1) from None
