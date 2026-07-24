# UdaPlay

UdaPlay is a stateful video-game research agent. It searches a persistent
Chroma knowledge base first, evaluates the retrieved evidence, falls back to
Tavily only when required, persists validated web facts, and returns cited
English and JSON reports.

## Project contents

- `Udaplay_01_solution_project.ipynb`: persistent RAG ingestion and semantic
  search.
- `Udaplay_02_solution_project.ipynb`: tools, state machine, session memory,
  web fallback, and five demonstrations.
- `lib/`: reusable implementation.
- `games/`: the 15 supplied game records.
- `tests/`: offline coverage and an opt-in live smoke test.

## Workflow

```text
question
  -> retrieve_game
  -> evaluate_retrieval
  -> accepted: build cited report
  -> rejected: game_web_search
               -> validate
               -> persist web memory
               -> build cited report
```

The visible `tool_trace` explains this routing without exposing private
chain-of-thought.

## Local setup

Use Python 3.11 or 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp config.env.example config.env
```

Open `config.env` and set `OPENAI_API_KEY` and `TAVILY_API_KEY`. Keep the
Vocareum `OPENAI_BASE_URL` unless the course workspace specifies a different
endpoint. The optional model and confidence values can be changed later.
Never commit or upload `config.env`.

Run all offline tests without API usage:

```bash
python -m pytest -v
```

Run the opt-in live API check:

```bash
UDAPLAY_RUN_LIVE=1 python -m pytest tests/test_live_smoke.py -v
```

Start Jupyter:

```bash
jupyter lab
```

Run `Udaplay_01_solution_project.ipynb` before
`Udaplay_02_solution_project.ipynb`.

## Udacity workspace check

Upload the complete project directory, create `config.env` beside the
notebooks, and install `requirements.txt` if the workspace packages are not
already available. From fresh kernels, run Notebook 1 and then Notebook 2.

Confirm that:

- the persistent games collection contains 15 records;
- an internal dataset answer does not use `game_web_search`;
- the FIFA 21 question uses Tavily on its first run;
- a fresh agent reuses the learned web-memory fact without Tavily;
- the follow-up question resolves FIFA 21 from session context;
- each report includes confidence, source type, citations, a decision summary,
  tool trace, and structured JSON.

## Submission archive

From this directory:

```bash
zip -r ../udaplay_submission.zip . \
  -x 'config.env' \
     '.venv/*' \
     'data/*' \
     '*/__pycache__/*' \
     '*/.pytest_cache/*' \
     '*/.ipynb_checkpoints/*' \
     '.git/*'
unzip -l ../udaplay_submission.zip
```

The archive must contain both exact solution notebook names, `lib/`, `games/`,
tests, `requirements.txt`, `config.env.example`, and this README. It must not
contain credentials, generated Chroma data, or a virtual environment.

