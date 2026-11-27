# Demo Video Script (about 6–8 minutes)

Run these steps from `assignmet/` with the venv active (`.venv\Scripts\activate`).
Use a large terminal font. Each step lists **what to run**, **what to point at**
and **what to say**. Speak in your own words; the lines below are a guide.

---

## 0. Intro (30 s)

**Show:** `SYSTEM_DESIGN.md` §3 (Mermaid diagram, as rendered on GitHub or in the VS Code preview).

**Say:** "This is a prototype drone security analyst for one property. It takes
simulated drone frames with telemetry, logs what it sees in a SQLite index,
raises alerts from explicit rules, and answers questions about past
observations. A model can describe a frame, but it never decides whether an
alert fires. That is always a deterministic rule."

## 1. Inputs and policy (45 s)

**Show:** `data/demo_scenario.json` (frames 001, 003, 007, 010) and `data/property_config.json`.

**Say:** "Each frame has a timestamp, a zone, GPS and altitude, and a caption
that stands in for what a detector would report. Some frames carry a track ID
so the same person can be followed across frames. The policy file holds the
restricted zones, the quiet hours of 22:00 to 06:00, the 5-minute loitering
threshold and the minimum confidence needed to alert."

## 2. Frame processing, events and alerts (2 min)

**Run:** `python -m drone_agent`

**Point at, in order:**
- **frame-001/002:** a vehicle event with color, make, model, zone, GPS and
  local time. The second entry raises an *info* repeated-entry notice. "It
  says *similar*, not *same*. We never claim identity."
- **frame-003:** a **critical** after-hours person alert, with evidence and a
  recommendation.
- **frame-004:** no second after-hours alert (de-duplicated for that night),
  but a **loitering** alert at exactly 5 minutes, listing both frames as evidence.
- **frame-005/006:** a daytime person and a delivery van are logged with no alert.
- **frame-007:** "Possibly a person" is logged with `conf=0.40` and **no alert**:
  "uncertain detections stay searchable but can't trigger alarms."
- **frame-009:** an after-hours **vehicle** alert, because vehicles are a
  configured category.
- **frame-010:** "No people or vehicles" produces no detections.
- **last line:** the re-delivered frame-003 is skipped without being analysed again.

## 3. Context across frames: summary and recommendations (1 min)

**Point at:** the `SUMMARY` block.

**Say:** "The summary is built from the database, not from a model's memory.
Events with the same track in a zone form one incident, for example
'00:01–00:06 main gate, person, 2 frames → after-hours and loitering', and
alerts are linked through their evidence IDs. Recommended actions are listed
by severity. Every line can be traced to stored rows."

## 4. Indexed search (1 min)

**Run:**
```powershell
python -m drone_agent --category truck
python -m drone_agent --category vehicle --since 2025-03-09T00:00 --until 2025-03-10T23:59
python -m drone_agent --question "What happened at the main gate?"
python -m drone_agent --question "What should I do?"
```
**Say:** "Search by category, zone and time window. Every query uses SQL
parameters. 'Truck' maps to vehicle events whose attributes say truck. Plain
questions are routed to the same safe queries."

*(Optional, only if Ollama works on your machine:)*
`python -m drone_agent --agent --question "Which vehicles came after midnight?"`.
"The LangChain agent can only call read-only search and alert tools."

## 5. Tests (30 s)

**Run:** `python -m unittest discover -s tests`

**Say:** "50 tests cover the quiet-hour edges (22:00 counts, 06:00 doesn't),
one alert per night across midnight, loitering at exactly the threshold, gaps
and multi-day tracks, the repeat-entry window, negation in captions, bad input,
and re-delivered frames."

## 6. Scalability: measured vs planned (1 min)

**Run:** `python -m drone_agent --db $env:TEMP\bench.sqlite --benchmark-frames 5000`

**Say:** "This is **measured**: about 2,000 frames per second on the ingest and
rules path, with p95 latency of about 2.5 ms on my laptop. Switching SQLite to
WAL mode was an 11× improvement over the default journal. It does **not**
include model inference, which will be the real bottleneck. **Planned, not
built:** sampling keyframes before inference, a bounded queue with batched
model calls, and Postgres plus object storage at multi-drone scale."

## 7. Model evaluation (45 s)

**Run:** `python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer mock`

**Say (choose the one that's true):**
- *If you ran the model:* "I ran Qwen3-VL-8B through Ollama on N labelled
  images. Precision and recall were …, latency was … per frame on …
  hardware. Here are its misses."
- *If you didn't:* "This harness measures precision, recall, attribute
  accuracy and latency against labels. Here it is with the text analyzer,
  which misses the scooter and the sedan because they're outside its
  vocabulary. The model adapter and evaluation are ready, but I haven't
  measured a real model, so I make no accuracy claim."

## 8. Close (20 s)

**Say:** "Limitations: simulated captions instead of real video, track IDs come
from the simulator, and no real model accuracy yet. AI tools helped with design,
code and tests (see the report); I reviewed and validated everything with the
tests and the benchmark shown here."

---

**Recording tips:** run every command once before recording so nothing is
slow or surprising. Hide unrelated windows and notifications. Make sure no
personal details are visible (emails, paths with your full name, tokens).
Upload as *unlisted* and check the link works in a private browser window.
