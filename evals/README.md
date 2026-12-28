# agent-evals

Golden-set benchmark for the WFO search agent, built on
[pydantic-evals](https://ai.pydantic.dev/evals/) with its built-in span-based
evaluators. The agent runs **in-process** — assembled by the same
`build_agent(agent_settings.create_model())` the server adapters use — against
a live orchestrator-core MCP server, so the benchmark measures agent behavior
only: which tools are called, in which order, with which arguments. Transport,
packaging and the A2A adapter are integration-test territory (`tests/`), not
eval territory.

## Setup

Start the backing services (a bare orchestrator-core with the MCP server and a
seeded database — the agent itself is not a container here):

```bash
docker compose -f docker-compose.yml up -d --wait
```

Then, from this folder (dependencies managed with [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
cp .env.example .env   # fill in the provider keys (gitignored). Real env vars win over .env.
uv run python run_eval.py                    # full golden set, once per model whose key is set
uv run python run_eval.py --models openai:gpt-6.1-terra   # one model
uv run python run_eval.py --cases fuzzy-search-nodes   # subset (smoke)
uv run python run_eval.py --repeat 5         # every case five times, averaged per case
uv run python run_eval.py --concurrency 8    # runs at once (default 4)
uv run python run_eval.py --fail-under 0.7   # CI gate: exit non-zero below the floor
```

`../eval-models.json` lists the models, one entry each: the model, the name
of the variable that holds its key (`api_key`) and, for an OpenAI-compatible
endpoint, the name of the variable that holds its URL (`api_base`). The
variables come from the environment or `.env`; an entry runs when they are
set and is reported as skipped otherwise. Scores are only comparable across runs on the same model.
The output is one table: the models as columns, a row per case, each cell the
route match and the argument-correctness pass rate averaged over the runs.

## The dataset

`wfo_search_dataset.yaml` is the hand-curated golden set in pydantic-evals'
native schema. Use a string for one request or a list of strings for successive
turns in the same conversation. Each attempt starts with fresh state. The runner
replays the agent's message history between turns and records the final answer.
For example, `form-fill-from-earlier-lookups` combines facts from two lookups
to prepare a workflow on the third turn.

| Evaluator | What it asserts |
| --- | --- |
| `TrajectoryMatch(order='exact')` | The tool-call sequence, byte-for-byte (binary). Used where exactly one route is right — including negative examples with an empty expected trajectory. |
| `TrajectoryMatch(order='in_order')` | F1 over the longest common subsequence — partial credit where a rule-consistent detour exists (e.g. `get_valid_operators` before a filtered search). |
| `AnyTrajectoryMatch` | `TrajectoryMatch` against each route in `expected_trajectories`, keeping the best score — for a case where more than one route is right (e.g. a filter-field check before a text search). Reported as `TrajectoryMatch`. |
| `ArgumentCorrectness(match_mode='subset')` | The prompt-influenced arguments of one call: entity type, identifiers passed through verbatim. |
| `ToolResultContains` | The last successful result among the named tools, optionally within a specific turn (counting from 1). All result checks must pass for the case outcome to pass. |
| `HasMatchingSpan` | Checks for a matching span. The saved report shows `NoRepeatedLookup` separately from the form outcome. |
| `MaxToolCalls(8)` (dataset-wide) | The prompt's call-budget discipline. |

Cases reference the deterministic seed data in `docker/core/seed.py`;
`metadata.failure_modes` tags the task shape, `metadata.curation_note` says why
the expected trajectory is the ideal one.

The file is kept in pydantic-evals' canonical serialized form: the
`yaml-language-server` header points at the generated
`wfo_search_dataset_schema.json` for IDE validation. After hand-editing cases,
round-trip the file to restore canonical form and refresh the schema:

```bash
uv run python -c "from evaluators import AnyTrajectoryMatch, EvalInput, ToolResultContains; from pydantic_evals import Dataset; \
  types = [AnyTrajectoryMatch, ToolResultContains]; \
  d = Dataset[EvalInput, str].from_file('wfo_search_dataset.yaml', custom_evaluator_types=types); \
  d.to_file('wfo_search_dataset.yaml', custom_evaluator_types=types)"
```

Tool calls are read from the
OpenTelemetry spans pydantic-ai emits (`Agent.instrument_all()` +
an SDK tracer provider, both set up by `run_eval.py`).

## Deliberately not included (yet)

Kept out until needed, as custom evaluators when they come:

- **Prompt-rule compliance** (no bare search, discover-before-filter, export
  only with a query) — deterministic checks derived from this agent's prompt.
- **Paired-bootstrap significance testing** — the statistically rigorous
  comparator; the committed-baseline comparison below uses a plain tolerance
  instead until noise proves it insufficient.

## Baseline

**The committed baselines are one report per model**, a full report of a
blessed run serialized with pydantic-evals' own `EvaluationReportAdapter`, with
the model in the file name: `baseline_report.openai-gpt-6.1-terra.json`. Every
benchmark run compares each model against its own baseline per case, and says
so when a model has none yet:

```bash
uv run python run_eval.py --repeat 5 --baseline baseline_report.json   # fail on per-case regression
uv run python run_eval.py --repeat 5 --save-report baseline_report.json  # bless a new baseline
```

`--repeat N` runs every case N times (pydantic-evals' own `repeat`): the model
does not take the same route every time, so one run of a case is a single
sample. The comparison is between per-case averages: a score average or an
assertion pass rate that drops more than `--tolerance` (default 0.2) below the
baseline's fails the run and names the case. A run that fails to execute counts
as 0 on everything its case measures. Improvements never fail. Compare
with the repeat count the baseline was blessed with. Re-bless the baseline
deliberately — in the same MR as the change that moves the numbers, on the
pinned model — so a baseline change is always a reviewed diff.

## CI

`.github/workflows/eval.yml` runs the benchmark on demand
(`workflow_dispatch`) and on PRs labeled `eval`. It reads
`../eval-models.json` and starts one job per entry: compose up the backing
services, run the golden set in-process from the branch's working tree, five
times per case, gate on the committed baseline plus the `--fail-under` floor.
A job gets only the repository secrets its entry names, and is skipped with a
notice when one of them is not set.
