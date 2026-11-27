# Drone Security Analyst Prototype

A small, local prototype that simulates drone frame descriptions and telemetry,
indexes observations in SQLite, applies explainable alert rules with
recommended actions, and answers grounded follow-up questions from the stored
events. The default workflow uses only the Python standard library plus
`tzdata` (IANA time zones on Windows). See [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md)
for the architecture, data model, decisions, and measured results.

## Requirements

- Python 3.10 or newer (checked with Python 3.12.10 on Windows 11).
- Optional: Ollama with a vision-language model for real image frames.
- Optional: LangChain extras (`requirements-agent.txt`) for the tool-calling agent.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the deterministic demo

From this directory:

```powershell
python -m drone_agent
```

The demo ingests [data/demo_scenario.json](data/demo_scenario.json) using the
policy in [data/property_config.json](data/property_config.json) and prints:

- each frame's caption and its events (time, zone, GPS/altitude, attributes,
  confidence for hedged captions);
- alerts with rule ID, severity, evidence event IDs, and a recommended action;
- an incident timeline that links frames of the same track and their alerts,
  followed by recommended actions in severity order;
- a grounded answer to a follow-up question.

The fixture covers: a repeated pickup-truck entry, a person at the main gate
after midnight who stays 5 minutes (after-hours + loitering), a daytime person
and delivery van (no alert), a hedged "possibly a person" (logged, low
confidence, no alert), a dog, an after-hours car, a "no people or vehicles"
frame (no detections), and a re-delivered frame (skipped idempotently).

The default database is in memory; pass `--db data/demo.sqlite` to persist it.

### Search and follow-up questions

```powershell
# Structured, parameterized search by category / zone / time window
python -m drone_agent --category truck
python -m drone_agent --category vehicle --since 2025-03-09T00:00 --until 2025-03-10T23:59
python -m drone_agent --zone "main gate"

# Deterministic natural-language follow-ups
python -m drone_agent --question "Show all truck events"
python -m drone_agent --question "What happened at the main gate?"
python -m drone_agent --question "What should I do?"
python -m drone_agent --question "Summarize the video"
```

Naive `--since/--until` values are interpreted in the property time zone. Add
`--quiet` to print only search results or the answer, without the frame log.
`--scenario data/demo_bad_frames.json` shows per-frame error handling.

### Property policy

Zones, quiet hours, after-hours categories, loitering threshold and maximum
gap, repeat-entry window, and the minimum confidence needed to alert all live
in [data/property_config.json](data/property_config.json). Pass another file
with `--config`; unknown keys are rejected. `--timezone` overrides the zone.

### Optional LangChain agent

```powershell
python -m pip install -r requirements-agent.txt
ollama pull qwen3:8b
python -m drone_agent --agent --agent-model qwen3:8b --question "What vehicles were seen after midnight?"
```

The agent can only call read-only `search_events` (category/zone/term/time)
and `list_alerts` tools. It never creates alerts.

### Optional local VLM

```powershell
ollama pull qwen3-vl:8b
python -m drone_agent --analyzer ollama --model qwen3-vl:8b --scenario <image-backed scenario>
```

Each frame needs an `image_path`. The checked-in scenario is text-only. A
missing image, an unreachable model, or malformed model output is reported as
`ANALYSIS_ERROR` for that frame. The run then continues and exits with status 1.
It never silently falls back to "no detections."

## Tests

```powershell
python -m unittest discover -s tests -v
```

53 tests pass with the LangChain extras installed. Without them, 52 pass and
the LangChain test is skipped. Coverage includes the fixture end to end,
quiet-hour boundaries (22:00 inclusive, 06:00 exclusive), cross-midnight
de-duplication, the loitering threshold, gap and multi-day cases, repeat-entry
window and attributes, negation and plurals in captions, low-confidence
gating, input validation, idempotency without re-analysis, schema migration,
SQL-injection-shaped search terms, summaries, follow-ups, and CLI error
isolation.

## Benchmark

```powershell
python -m drone_agent --db $env:TEMP\bench.sqlite --benchmark-frames 5000
```

This uses a mixed synthetic workload: 80% empty frames, 10% vehicle entries,
and 10% tracked people at night, so every rule runs. It reports frames/s and
p50/p95/max per-frame latency. Latest local results are in
SYSTEM_DESIGN.md §10. The benchmark excludes VLM inference.

## Model evaluation

```powershell
python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer mock
python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer ollama --out vlm_eval_report.json
```

This reports per-category precision, recall and F1, attribute accuracy,
latency, and per-frame misses and false positives against hand-written labels.
The mock run only checks the harness. Real numbers need permissioned images in
`data/eval_images/` (see the README there) and Ollama.

## Experiments

```powershell
python -m pip install -r requirements-docs.txt
python experiments/run_experiments.py
```

This runs four experiments (about 2 minutes) comparing the reviewed code with
the original implementation, which is preserved in `experiments/baseline.py`:
SQLite journaling (E1), loitering cost as a track grows (E2), caption-analyzer
robustness (E3) and end-to-end alert correctness (E4). It writes
`experiments/results.json` and `docs/figures/*.png`.

## Report

[docs/REPORT.pdf](docs/REPORT.pdf) is the submission report: approach,
assumptions, examples, test results, measurements, limitations and AI-tool
use. Its examples and test counts are generated from the code, and its
experiment numbers come from `experiments/results.json`. To rebuild it, run
`python docs/build_report.py`.

## Layout

- `drone_agent/config.py`: `PropertyConfig` policy, loaded from JSON.
- `drone_agent/models.py`: frame validation (required fields, timestamp,
  telemetry ranges) and detection types.
- `drone_agent/analyzer.py`: deterministic caption analyzer and the optional
  Ollama VLM adapter with JSON validation.
- `drone_agent/storage.py`: SQLite schema (WAL for files), idempotent
  indexing, queries, and migration.
- `drone_agent/rules.py`: after-hours, loitering, and repeat-entry rules, plus
  recommendations.
- `drone_agent/context.py`: incident timeline, summary, and follow-up answers.
- `drone_agent/langchain_agent.py`: optional read-only tool-calling agent.
- `drone_agent/pipeline.py`: validate → dedupe → analyze → index → rules.
- `drone_agent/cli.py`: demo, structured search, and benchmark.
- `drone_agent/evaluate.py`: analyzer evaluation against labelled frames.

## AI-assisted development

See SYSTEM_DESIGN.md §11. In short, Copilot (VS Code) produced the first design
and implementation. Claude Code (Claude Opus 5.5) then reviewed it against the
assignment checklist, fixed the defects it found, and added the features and
tests listed in §13.
