# Demo Video Script (about 8 minutes)

Every command below was dry-run in PowerShell on Windows 11 from a fresh clone
of the repo. Expected output is described under each step.

## Before recording (do once, off camera)

```powershell
cd <path>\Drone-Security-Analyst-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests      # warm-up; should end with OK
cls
```

- Terminal font about 16–18 pt, a wide window, a dark theme.
- Open `SYSTEM_DESIGN.md` in the VS Code preview (Ctrl+Shift+V) at §3, the diagram.
- Close email, Slack and notifications. Hide anything personal.

---

## Step 1: Intro and architecture (≈45 s)

**Show:** the `SYSTEM_DESIGN.md` preview at the §3 Mermaid diagram.

**Say:** "This prototype is a drone security analyst for one property. Simulated
drone frames with GPS and altitude go through validation, a frame analyzer, a
SQLite index and a rule engine. Alerts come only from explicit, configurable
rules, never from a model, and each alert links to its evidence and carries a
recommended action."

## Step 2: Inputs and policy (≈45 s)

**Show:** `data/demo_scenario.json` (scroll through frame-001, frame-003,
frame-007, frame-010), then `data/property_config.json`.

**Say:** "Each frame has a timestamp, a zone, GPS, altitude and a caption that
stands in for what a camera model would report. Track IDs let us follow the
same person across frames. The policy file sets the restricted zones (main gate
and back fence), quiet hours from 22:00 to 06:00, a 5-minute loitering
threshold, and a minimum confidence of 0.5 before anything can alert."

## Step 3: Process the frames (≈2 min) ★ main part

```powershell
python -m drone_agent
```

**Scroll slowly and point at:**

| Output | What to say |
|---|---|
| frame-001 `EVENT … vehicle/entry at garage @18.5204,73.8567 alt 22m (color=blue, make=Ford, model=F-150 …)` | "A vehicle logged with its attributes, place, GPS and time." |
| frame-002 `ALERT [info] repeated_vehicle_entry` | "A second similar entry gives a *review* notice. It says similar, not the same car. We never claim identity." |
| frame-003 `ALERT [critical] after_hours_person … recommend: …` | "A person at a restricted zone after hours raises a critical alert, with the evidence event and a recommendation." |
| frame-004 `ALERT [warning] person_loitering … 5 min 0 s across 2 frames` | "Same track five minutes later. No duplicate after-hours alert, but it hits the loitering threshold. The context is carried across frames." |
| frame-005 / frame-006 | "The same gate in daytime: logged, no alert." |
| frame-007 `conf=0.40`, no alert | "'Possibly a person' is uncertain, so it is stored and searchable but can't trigger an alarm." |
| frame-008 dog, no alert | "Animals aren't a configured after-hours category." |
| frame-009 `ALERT [warning] after_hours_vehicle` | "A car at 2 a.m. Vehicles are configured as an after-hours category." |
| frame-010 no events | "'No people or vehicles': negation is handled, so there's no false detection." |
| last `frame-003 already indexed; skipped` | "A re-delivered frame is skipped *before* analysis, so it never costs model time again." |

## Step 4: Context summary and recommendations (≈1 min)

**Point at** the `SUMMARY` block at the bottom of the same output.

**Say:** "The summary is built from the database, not from model memory. Frames
of the same track form one incident, for example '00:01–00:06 main gate,
person, 2 frames, after-hours plus loitering'. Uncertain sightings are flagged
for review. Recommended actions are sorted by severity."

Optional, as a follow-up question:

```powershell
python -m drone_agent --quiet --question "What should I do?"
```
→ the recommendations, critical first.

## Step 5: Indexed search by category, time and zone (≈1.5 min)

```powershell
cls
python -m drone_agent --quiet --category truck
```
→ `RESULTS 2`: the blue F-150 at 12:00 and 12:45. *"'Truck' maps to vehicle events whose attributes say truck."*

```powershell
python -m drone_agent --quiet --category vehicle --since 2025-03-09T22:00 --until 2025-03-10T06:00
```
→ `RESULTS 1`: the black car at 02:10. *"A time-window search; naive times use the property time zone."*

```powershell
python -m drone_agent --quiet --zone "back fence"
```
→ the low-confidence person and the dog.

```powershell
python -m drone_agent --quiet --question "What happened at the main gate?"
python -m drone_agent --quiet --question "Were there any alerts?"
python -m drone_agent --quiet --question "What was the weather?"
```
→ 5 gate observations; 4 alerts with evidence IDs; the last one refuses: *"It only answers from indexed data and won't make things up."*

**Say:** "Every search runs as a parameterized SQL query."

## Step 6: Robustness, bad input and persistence (≈45 s)

```powershell
cls
python -m drone_agent --scenario data/demo_bad_frames.json --quiet --question "Were there any alerts?"
```
→ three `ANALYSIS_ERROR` lines (bad timestamp, latitude 123, missing zone). The valid frame is still processed and raises its after-hours alert. *"Bad frames are reported, never silently dropped, and they don't stop the run."*

```powershell
python -m drone_agent --db data\demo.sqlite --quiet --question "Summarize the video"
python -m drone_agent --db data\demo.sqlite | Select-String "already indexed|SUMMARY"
Remove-Item data\demo.sqlite*
```
→ the second run skips all frames as already indexed, and the summary still shows 4 alerts. *"The index persists on disk, and re-ingesting is idempotent: no duplicate events or alerts."*

## Step 7: Tests (≈30 s)

```powershell
cls
python -m unittest discover -s tests -v
```
→ scroll briefly, ending with `Ran 51 tests … OK (skipped=1)`. Without the
LangChain extras, the one skipped test is the optional agent test.

**Say:** "Tests cover the exact edges: 22:00 alerts, 06:00 doesn't; one alert
per night across midnight; loitering at exactly 300 seconds; gaps and multi-day
tracks; the repeat-entry window; negation in captions; bad input; re-delivered
frames; and SQL-injection-shaped searches."

## Step 8: Scalability, measured vs planned (≈1 min)

```powershell
cls
python -m drone_agent --db $env:TEMP\bench.sqlite --benchmark-frames 5000
Remove-Item $env:TEMP\bench.sqlite*
```
→ about 2,000–3,300 frames/s, p95 about 1.5–2.5 ms (it varies between runs; quote what's on screen).

**Say:** "**Measured:** this is the ingest and rules path on file-backed SQLite
with a mixed workload where every rule fires. Switching SQLite to WAL mode gave
about 11× on the same code. It excludes model inference, which will be the
real bottleneck. **Planned, not built:** sampling keyframes before inference, a
bounded queue with batched model calls, and Postgres plus object storage at
multi-drone scale."

## Step 9: Model evaluation (≈45 s)

```powershell
python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer mock
```
→ person recall 0.75, vehicle recall 0.6, animal 1.0; attribute accuracy 0.667.

**Say (only what is true):**
- *Without a real model run:* "This harness scores any analyzer against
  hand-made labels: precision, recall, attribute accuracy and latency. With the
  text analyzer it misses the scooter rider and the sedan, which are outside its
  vocabulary. The Qwen3-VL adapter through Ollama is built and tested with mocks,
  but I haven't measured a real model, so I make no accuracy claim."
- *If you ran Ollama:* show `--analyzer ollama` and state the numbers and your hardware.

## Step 10: Close (≈20 s)

**Show:** `docs/REPORT.pdf` (scroll through it quickly).

**Say:** "Limitations: simulated captions instead of video, track IDs come from
the simulator, and no real model accuracy yet. AI tools (Copilot and Claude
Code) helped with design, code and tests; the report explains exactly how. I
validated everything with the tests and the benchmark you just saw. Thanks."

---

**After recording:** upload as *unlisted*, check the link in a private window,
and put it in `VIDEO_URL` in `docs/build_report.py`.
