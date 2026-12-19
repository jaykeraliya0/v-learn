# v-learn

Turn a YouTube video into something you can learn from: notes, chapters, a
glossary, flashcards and a quiz, with every point linked to the moment in the
video where it's said. Then quiz yourself in the terminal, or ask the video
questions.

```bash
v-learn https://youtu.be/o-wv_szZ0V0          # → notes/<video-title>.md
v-learn quiz o-wv_szZ0V0                      # take the quiz, graded by AI
v-learn ask o-wv_szZ0V0 "What does he say about AGI?"
```

See [a real example](examples/andrew-ng-the-biggest-opportunities-in-ai-aren-t-where-you-think.md)
made from a 38-minute interview in about 30 seconds.

Built with Python, **LangChain** (LCEL), OpenAI, Typer, Rich and pytest.

## What you get

`v-learn <url>` writes one Markdown file (great in Obsidian, Notion or GitHub) with:

- **Summary** of the whole video
- **Key takeaways**, each linked to its timestamp
- **Chapters** with timestamps, like YouTube chapters
- **Glossary** of the terms and tools the video uses
- **Flashcards** (click a question to reveal the answer)
- **Quiz** with multiple-choice and short-answer questions

`v-learn quiz` asks the quiz questions in the terminal. Multiple choice is checked
instantly; short answers are graded by the model, which explains what you missed.
At the end you get your score and links to the parts of the video to rewatch.

`v-learn ask` and `v-learn chat` answer questions from the transcript and cite
timestamps like `[12:34]`, which link to that moment in the video. Chat remembers
the conversation, so follow-ups like "why does that matter?" work.

## LangChain techniques used

| Technique | Where | Why |
|---|---|---|
| **LCEL** composition (`\|`, `RunnableParallel`, `RunnablePassthrough.assign`, `RunnableBranch`) | `pack.py`, `qa.py` | Each pipeline is one declarative chain |
| **Map-reduce** with `.map()` and `max_concurrency` | `pack.py` | Notes on each 3-minute part run in parallel; long videos never overflow the context window |
| **Structured output** (`with_structured_output` + Pydantic) | `pack.py`, `quiz.py` | Chapters, quiz questions and grades come back as validated objects, not text to parse |
| **Custom retriever** (`BaseRetriever` subclass) | `retrieval.py` | Hybrid search: BM25 for exact names and terms, embeddings for meaning, merged with reciprocal rank fusion |
| **Conversational RAG** (`MessagesPlaceholder`, question rewriting) | `qa.py` | Follow-up questions are rewritten into standalone ones before searching |
| **Custom LLM cache** (`BaseCache` subclass on SQLite) | `cache.py` | Re-running on a video costs nothing and takes seconds |
| **Retries** (`.with_retry` on validation errors only) | `llm.py` | Recovers from the occasional malformed model output; doesn't retry bad API keys |
| **Callbacks** (`BaseCallbackHandler`) | `pack.py` | Live progress in the terminal from named steps in the chain |
| **Fake models** for tests | `tests/` | The whole pipeline is tested offline, with no API calls |

### How the learning pack is built

```
transcript ──► split into ~3-minute parts (with [mm:ss] markers)
                    │
                    ▼  map: one structured "notes" call per part, in parallel
               notes on every part
                    │
                    ▼  reduce: five chains in parallel (RunnableParallel)
     chapters · summary + takeaways · glossary · flashcards · quiz
                    │
                    ▼
            Markdown with timestamp links  +  saved JSON (for `quiz`)
```

Working from notes instead of the raw transcript keeps every prompt small, so a
three-hour video works the same way as a ten-minute one.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
uv sync                      # create .venv and install everything
cp .env.example .env         # then put your key in .env
```

## Usage

Run commands with `uv run v-learn ...`, or activate the environment first
(`source .venv/bin/activate`) and just type `v-learn ...`.

```bash
# Build the learning pack (`v-learn <url>` is short for `v-learn notes <url>`)
v-learn "https://www.youtube.com/watch?v=o-wv_szZ0V0"
v-learn notes o-wv_szZ0V0 --output-dir ~/notes/ai

# Quiz yourself (reuses the pack from `notes`, or builds one)
v-learn quiz o-wv_szZ0V0

# Ask one question, or have a conversation
v-learn ask o-wv_szZ0V0 "What are the biggest AI opportunities they discuss?"
v-learn chat https://youtu.be/o-wv_szZ0V0

# Print or save the transcript (no API key needed)
v-learn transcript o-wv_szZ0V0 --timestamps -o transcript.txt

# Help for any command
v-learn --help
v-learn quiz --help
```

### Options

| Option | Commands | Description |
|---|---|---|
| `-o`, `--output-dir` | notes | Folder for the Markdown file (default `notes`) |
| `-m`, `--model` | notes, quiz, ask, chat | OpenAI chat model (default `gpt-6-luna`) |
| `-k`, `--top-k` | ask, chat | Transcript passages sent to the model per question (default 4) |
| `-l`, `--language` | all | Transcript language code; repeat for fallbacks, e.g. `-l de -l en` |
| `--no-cache` | notes, quiz, ask, chat | Don't reuse or save model responses and packs |
| `-t`, `--timestamps` | transcript | Start each line with its time |
| `-o`, `--output` | transcript | Save the transcript to a file |

### Environment variables

Set these in your shell or in a `.env` file in the folder you run `v-learn` from.

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | yes (except `transcript`) | Your OpenAI API key |
| `V_LEARN_CHAT_MODEL` | no | Default chat model, overridden by `--model` |
| `V_LEARN_EMBEDDING_MODEL` | no | Embedding model (default `text-embedding-3-small`) |
| `V_LEARN_CACHE_DIR` | no | Where packs and cached responses go (default `~/.cache/v-learn`) |

Optional: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to see every chain,
step and prompt in [LangSmith](https://smith.langchain.com). No code changes needed.

## Install as a global command

To use `v-learn` from any folder without `uv run`:

```bash
uv tool install --editable .
```

## Development

```bash
uv run pytest            # run the tests (no network or API calls)
uv run ruff check .      # lint
uv run ruff format .     # format
```

### Project layout

```
src/v_learn/
├── cli.py         # the `v-learn` command: arguments, progress and terminal output
├── config.py      # settings, defaults and environment variables
├── youtube.py     # URL parsing, transcripts with timestamps, titles, time formatting
├── documents.py   # split a transcript into time windows (LangChain Documents)
├── prompts.py     # every prompt, in one place
├── llm.py         # OpenAI models, retries and friendly API errors
├── cache.py       # SQLite cache for model responses
├── pack.py        # the learning pack: schemas and the map-reduce chain
├── render.py      # pack → Markdown with timestamp links
├── quiz.py        # grading quiz answers
├── retrieval.py   # hybrid BM25 + vector retriever
├── qa.py          # conversational question answering with citations
├── errors.py      # exception types shown to the user
└── __main__.py    # enables `python -m v_learn`
tests/             # pytest tests, one file per module, plus fakes.py
examples/          # a real learning pack made by v-learn
```
