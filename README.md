# Drone Security Analyst Agent

A prototype security analyst for a drone patrolling one property. It takes
drone frames with telemetry (time, GPS, altitude), logs every person, vehicle
and animal it sees in a searchable SQLite index, raises alerts from explicit
rules, and recommends what to do next.

**Design rule:** a model may *describe* a frame, but only deterministic,
configurable rules decide whether an alert fires. Every alert links to its
evidence frames.

📄 **Report:** submitted separately as a PDF. To regenerate it locally, run `python docs/build_report.py` ·
🏗️ **Design and decisions:** [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md)

## Results at a glance

| | Reviewed system | Original version |
|---|---|---|
| Targeted alert scenarios handled correctly | **7 / 7** | 0 / 7 (8 false alarms) |
| Tricky captions understood (plurals, negation) | **22 / 22** | 11 / 22 |
| Automated tests | **53 passing** | 12 |
| Ingest + rules throughput | **≈4,800 frames/s** | ≈370 frames/s |
| Loitering check cost after 3,000 frames | **0.03 ms (flat)** | 15.5 ms (growing) |

All numbers are reproducible with `python experiments/run_experiments.py`
(see [Experiments](#experiments)). They exclude model inference.

---

## Quick start (about 2 minutes)

Requires **Python 3.10+**. Tested on Windows 11 with Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m drone_agent
```

> On Windows, if activation is blocked, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### What you will see

The demo processes 10 simulated frames from
[data/demo_scenario.json](data/demo_scenario.json):

| Frame | Situation | Result |
|---|---|---|
| 001–002 | Blue Ford F-150 enters the garage twice | Vehicle logged with attributes; **info**: repeat-entry review |
| 003 | Person at the main gate at 00:01 | **critical**: after-hours person |
| 004 | Same person still there at 00:06 | **warning**: loitering (5 min), no duplicate alert |
| 005–006 | Person and delivery van at the gate in daytime | Logged, no alert |
| 007 | "Possibly a person" at night | Logged with confidence 0.40, **no alert** (uncertain) |
| 008 | Dog at the back fence | Logged, no alert |
| 009 | Black car enters the gate at 02:10 | **warning**: after-hours vehicle |
| 010 | "No people or vehicles visible" | No false detection |
| (repeat of 003) | Same frame delivered again | Skipped, no duplicates |

It ends with a **summary**: an incident timeline across frames and
recommended actions, ordered by severity.

---

## Try it

`--quiet` prints only the answer, without the frame log.

**Search the index by category, time or zone**
```powershell
python -m drone_agent --quiet --category truck
python -m drone_agent --quiet --category vehicle --since 2025-03-09T22:00 --until 2025-03-10T06:00
python -m drone_agent --quiet --zone "back fence"
```

**Ask follow-up questions** (answers come only from indexed data)
```powershell
python -m drone_agent --quiet --question "What happened at the main gate?"
python -m drone_agent --quiet --question "Were there any alerts?"
python -m drone_agent --quiet --question "What should I do?"
python -m drone_agent --quiet --question "Summarize the video"
```

**See error handling** (bad frames are reported; the valid frame is still processed)
```powershell
python -m drone_agent --scenario data/demo_bad_frames.json --quiet
```

**Keep the index on disk** (re-running is idempotent)
```powershell
python -m drone_agent --db data/demo.sqlite
```

---

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover exact rule boundaries (22:00 alerts, 06:00 doesn't), one alert
per night across midnight, loitering at exactly the threshold, gaps, multi-day
tracks, restarts and out-of-order frames, the repeat-entry window, negation and
plurals in captions, bad input, duplicate frames, and SQL-injection-shaped
searches. 53 pass. Without the optional LangChain extras, 52 pass and 1 is
skipped.

## Experiments

```powershell
python -m pip install -r requirements-docs.txt
python experiments/run_experiments.py      # about 2 minutes
```

These compare the reviewed code with the original version, which is preserved
in [experiments/baseline.py](experiments/baseline.py):

| | Measures |
|---|---|
| **E1** | SQLite journaling mode: throughput and alert latency |
| **E2** | Loitering-rule cost as one continuous track grows |
| **E3** | Caption-analyzer accuracy on adversarial captions |
| **E4** | End-to-end alert correctness on targeted scenarios |

Output goes to `experiments/results.json` and `docs/figures/`. The benchmark
alone: `python -m drone_agent --db bench.sqlite --benchmark-frames 5000`.

---

## Configuration

All alert policy lives in
[data/property_config.json](data/property_config.json): restricted zones,
quiet hours (22:00–06:00), which categories alert after hours, the loitering
threshold (300 s) and maximum gap, the repeat-entry window, and the minimum
confidence needed to alert (0.5). Use `--config other.json` for another
property. Unknown keys are rejected.

## Optional extras

These are not needed for the demo, tests or experiments.

| Extra | Setup | Use |
|---|---|---|
| Local vision model (Qwen3-VL via Ollama) | `ollama pull qwen3-vl:8b` | `python -m drone_agent --analyzer ollama --scenario <file with image_path>` |
| Model evaluation harness | images in `data/eval_images/` ([README](data/eval_images/README.md)) | `python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer ollama` |
| LangChain Q&A agent (read-only tools) | `pip install -r requirements-agent.txt`, `ollama pull qwen3:8b` | `python -m drone_agent --agent --question "What vehicles came after midnight?"` |

The real vision model has **not** been evaluated for this submission, so no
model accuracy is claimed. `--analyzer mock` shows how the harness works.

---

## Project layout

```text
drone_agent/
  pipeline.py        validate -> skip duplicates -> analyze -> index -> rules
  models.py          frame validation (fields, timestamp, GPS/altitude ranges)
  analyzer.py        caption analyzer (default) + Ollama vision adapter
  storage.py         SQLite index (WAL), queries, migration
  rules.py           after-hours, loitering, repeat-entry rules + recommendations
  context.py         incident timeline, summary, follow-up answers
  config.py          property policy loaded from JSON
  cli.py             demo, search, benchmark
  evaluate.py        precision/recall harness for analyzers
  langchain_agent.py optional read-only agent
data/                demo scenario, bad-frame sample, policy, evaluation labels
tests/               53 unit and end-to-end tests
experiments/         original baseline, experiment runner, results.json
docs/                report generator (build_report.py), figures
SYSTEM_DESIGN.md     architecture, data model, rules, 28 logged decisions
```

## Limitations

- Frames are simulated captions, not real video. Track IDs come from the
  simulator.
- The default analyzer has a small vocabulary. It is a stand-in for a real
  detector.
- No real vision-model accuracy has been measured yet.
- It is a prototype: it has no authentication, encryption or retention
  controls.

## AI assistance

GitHub Copilot drafted the first version, which is preserved as the
experimental baseline. Claude Code reviewed it against the requirements, fixed
the defects measured in the experiments, and added features, tests and the
report. Details are in report §12 and SYSTEM_DESIGN.md §11 and §13.
