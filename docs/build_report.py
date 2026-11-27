"""Build the submission report PDF (docs/REPORT.pdf).

    python -m pip install reportlab   # docs-only dependency, not needed to run the app
    python docs/build_report.py

Examples (frames, events, alerts, summary, search, test counts, evaluation
metrics) are generated live from the code at build time, so the report always
matches the implementation. Fill in the PERSONAL section below, then rebuild.
"""
from __future__ import annotations

import io
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from drone_agent.analyzer import TextDescriptionAnalyzer  # noqa: E402
from drone_agent.config import PropertyConfig, load_zone  # noqa: E402
from drone_agent.context import SecurityAnalyst  # noqa: E402
from drone_agent.evaluate import evaluate  # noqa: E402
from drone_agent.pipeline import DroneSecurityPipeline  # noqa: E402
from drone_agent.rules import AlertRules  # noqa: E402
from drone_agent.storage import SQLiteIndex  # noqa: E402

# =============================================================================
# PERSONAL: fill these in yourself. Anything left as None prints as a
# highlighted TODO so it cannot be submitted by accident.
# =============================================================================
CANDIDATE_NAME: str | None = "Shivam Rai"
REPO_URL: str | None = "https://github.com/shivamrai009/Drone-Security-Analyst-Agent"         # private GitHub repository
VIDEO_URL: str | None = None         # unlisted demo video link
# Your own account: which parts you wrote, reviewed, or changed by hand, and
# what you had to learn or still don't fully understand. Be specific and honest.
PERSONAL_AI_NOTES: str | None = (
    "I directed the review against the assignment checklist, decided which changes to make, "
    "ran the demo and the test suite myself during a dry run, and set up and secured the "
    "private repository."
)
LEARNING_GAPS: str | None = None     # optional; the bullet is omitted when None
# If you ran the real VLM evaluation, paste the summary numbers/notes here.
VLM_RESULTS: str | None = None
# =============================================================================

ACCENT = colors.HexColor("#1f4e79")
LIGHT = colors.HexColor("#eef3f8")
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=ACCENT, fontSize=15, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=ACCENT, fontSize=12, spaceBefore=8, spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=5)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.5, leading=11)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.3, leading=10.5, spaceAfter=0)
CODE = ParagraphStyle("Code", parent=styles["Code"], fontSize=7.4, leading=9.2, backColor=LIGHT,
                      borderPadding=5, leftIndent=4, rightIndent=4, spaceBefore=3, spaceAfter=7)


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, style)


def todo(value: str | None, hint: str) -> str:
    if value:
        return escape(value)
    return f'<font backColor="#fff3a0"><b>[TODO: {escape(hint)}]</b></font>'


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(item, BODY, bulletText="•") for item in items]


def table(rows: list[list[str]], widths: list[float], header: bool = True) -> Table:
    data = [[Paragraph(str(cell), CELL) for cell in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), LIGHT)]
    t.setStyle(TableStyle(style))
    return t


def code(text: str, width: int = 104) -> Preformatted:
    """Monospace block, hard-wrapped so long lines never run off the page."""
    out: list[str] = []
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        if len(line) <= width:
            out.append(line)
            continue
        wrapped = _wrap(line.strip(), width - indent - 4)
        out.append(" " * indent + wrapped[0])
        out += [" " * (indent + 4) + rest for rest in wrapped[1:]]
    return Preformatted("\n".join(out), CODE)


# ----------------------------------------------------------------- live data
def run_demo() -> dict:
    config = PropertyConfig.from_file(ROOT / "data" / "property_config.json")
    index = SQLiteIndex(":memory:", config.timezone)
    pipeline = DroneSecurityPipeline(TextDescriptionAnalyzer(), index, AlertRules(index, config))
    scenario = json.loads((ROOT / "data" / "demo_scenario.json").read_text(encoding="utf-8"))
    results = [pipeline.process(frame) for frame in scenario["frames"]]
    analyst = SecurityAnalyst(index, min_confidence=config.min_alert_confidence)
    data = {
        "config": config,
        "scenario": scenario["frames"],
        "results": results,
        "events": index.query_events(),
        "alerts": index.query_alerts(),
        "summary": analyst.summarize(),
        "truck": index.query_events(category="truck"),
        "night_vehicles": index.query_events(category="vehicle", since="2025-03-09T22:00",
                                             until="2025-03-10T06:00"),
        "answer_gate": analyst.answer("What happened at the main gate?"),
        "zone": load_zone(config.timezone),
    }
    index.close()
    return data


def run_tests() -> dict:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    return {"run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "skipped": len(result.skipped)}


def run_eval() -> dict:
    labels = json.loads((ROOT / "data" / "vlm_eval_labels.json").read_text(encoding="utf-8"))
    return evaluate(TextDescriptionAnalyzer(), labels["items"], ROOT)


def local(ts: str, zone) -> str:
    return datetime.fromisoformat(ts).astimezone(zone).strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------- diagram
def architecture_diagram() -> Drawing:
    w, h = 170 * mm, 78 * mm
    d = Drawing(w, h)

    def box(x, y, bw, bh, title, sub="", fill=LIGHT):
        d.add(Rect(x, y, bw, bh, rx=4, ry=4, fillColor=fill, strokeColor=ACCENT, strokeWidth=0.8))
        d.add(String(x + bw / 2, y + bh - 12, title, fontName="Helvetica-Bold", fontSize=7.6,
                     textAnchor="middle", fillColor=colors.HexColor("#14324f")))
        for i, line in enumerate(sub.split("\n") if sub else []):
            d.add(String(x + bw / 2, y + bh - 22 - i * 8.5, line, fontName="Helvetica", fontSize=6.4,
                         textAnchor="middle", fillColor=colors.HexColor("#33475b")))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=ACCENT, strokeWidth=0.9))
        import math
        ang = math.atan2(y2 - y1, x2 - x1)
        s = 4.5
        d.add(Polygon([x2, y2, x2 - s * math.cos(ang - 0.4), y2 - s * math.sin(ang - 0.4),
                       x2 - s * math.cos(ang + 0.4), y2 - s * math.sin(ang + 0.4)],
                      fillColor=ACCENT, strokeColor=ACCENT))

    bw, bh = 30 * mm, 17 * mm
    top = h - bh - 4
    xs = [2 * mm + i * (bw + 4.5 * mm) for i in range(5)]
    box(xs[0], top, bw, bh, "Simulator", "frames + telemetry\n(JSON)")
    box(xs[1], top, bw, bh, "Validation", "fields, ISO time,\nGPS/alt ranges")
    box(xs[2], top, bw, bh, "Dedupe check", "skip known frame_id\n(no re-analysis)")
    box(xs[3], top, bw, bh, "Analyzer", "text (default) |\nQwen3-VL via Ollama")
    box(xs[4], top, bw, bh, "Normalizer", "events + zone +\ntrack + GPS")
    for i in range(4):
        arrow(xs[i] + bw, top + bh / 2, xs[i + 1], top + bh / 2)

    mid = top - bh - 9 * mm
    box(xs[4], mid, bw, bh, "Rule engine", "after-hours, loiter, repeat\n(property_config.json)")
    box(xs[2] + 8 * mm, mid, bw + 10 * mm, bh, "SQLite index (WAL)", "frames / events / alerts\nUTC time, indexed")
    arrow(xs[4] + bw / 2, top, xs[4] + bw / 2, mid + bh)
    arrow(xs[4] + bw * 0.25, top, xs[2] + 8 * mm + bw + 10 * mm - 6, mid + bh)
    arrow(xs[4], mid + bh / 2, xs[2] + 8 * mm + bw + 10 * mm, mid + bh / 2)
    d.add(String((xs[2] + 8 * mm + bw + 10 * mm + xs[4]) / 2, mid + bh / 2 - 9, "alerts",
                 fontName="Helvetica", fontSize=6, textAnchor="middle", fillColor=ACCENT))

    low = mid - bh - 9 * mm
    cx = xs[2] + 8 * mm + (bw + 10 * mm) / 2
    outs = [("Context manager", "incident timeline,\nsummary, follow-ups"),
            ("Structured search", "category / zone /\ntime / term"),
            ("LangChain agent", "optional, read-only\ntools")]
    ox = [xs[1], xs[2] + 8 * mm, xs[3] + 14 * mm]
    for (title, sub), x in zip(outs, ox):
        box(x, low, bw + 6 * mm, bh, title, sub, fill=colors.white)
        arrow(cx, mid, x + (bw + 6 * mm) / 2, low + bh)
    return d


# -------------------------------------------------------------------- report
def build(out: Path) -> None:
    demo, tests, ev = run_demo(), run_tests(), run_eval()
    zone = demo["zone"]
    cfg = demo["config"]
    story: list = []
    W = 170 * mm

    # Title block
    story += [
        p('<font size="20" color="#1f4e79"><b>Drone Security Analyst Agent</b></font>', BODY),
        Spacer(1, 4),
        p('<font size="11">Prototype report: approach, assumptions, and results</font>', BODY),
        Spacer(1, 6),
        table([
            ["Candidate", todo(CANDIDATE_NAME, "your name")],
            ["Code repository", todo(REPO_URL, "private GitHub URL")],
            ["Demo video", escape(VIDEO_URL) if VIDEO_URL else "Not included; see section 12 to reproduce"],
            ["Report built", datetime.now().strftime("%Y-%m-%d") + " from the code at build time"],
        ], [35 * mm, W - 35 * mm], header=False),
        Spacer(1, 8),
    ]

    story.append(p("1. Summary", H1))
    story += bullets([
        "A Python prototype turns simulated drone frames and telemetry into a timestamped "
        "SQLite index of observations, raises alerts from explicit, configurable rules, "
        "attaches a recommended action to each alert, and answers grounded follow-up questions.",
        f"On the demo scenario ({len(demo['scenario'])} frame deliveries) it logs "
        f"{len(demo['events'])} observations and raises {len(demo['alerts'])} alerts "
        "(after-hours person, loitering, after-hours vehicle, repeated vehicle entry). "
        "It correctly stays silent for daytime activity, uncertain detections, animals, and "
        "re-delivered frames.",
        f"{tests['run']} automated tests: {tests['run'] - tests['failures'] - tests['errors'] - tests['skipped']} "
        f"passed, {tests['failures'] + tests['errors']} failed, {tests['skipped']} skipped "
        "(the skip is the optional LangChain test when its extras are not installed).",
        "Measured ingest + rule throughput is about 2,000 frames/s (p95 2.5 ms) with "
        "file-backed SQLite in WAL mode. This excludes model inference.",
        "A local VLM adapter (Qwen3-VL-8B via Ollama) and an evaluation harness are "
        "implemented. " + ("Real-model results are in section 8." if VLM_RESULTS else
                           "<b>A real-model accuracy evaluation has not been run yet</b>, "
                           "so no model-accuracy claim is made."),
    ])

    story.append(p("2. Feature specification", H1))
    story.append(p("<b>Owner value:</b> the owner can see what happened on the property, where, "
                   "and when, and what to do about it, without watching the whole drone feed. "
                   "Every alert explains which rule fired and links to its evidence frames."))
    story.append(p("<b>Key requirements</b>"))
    story += bullets([
        "Ingest timestamped frames with telemetry (GPS, altitude) and keep the evidence "
        "needed to explain each event.",
        "Detect and log people, vehicles, and animals with time, zone, location, attributes, and "
        "confidence; search by category, zone, time window, or attribute.",
        "Raise immediate alerts from transparent rules (after-hours presence of configured "
        "categories in restricted zones, loitering, repeated vehicle entry), de-duplicated, "
        "each with a deterministic recommendation.",
    ])

    story.append(p("3. Architecture", H1))
    story.append(architecture_diagram())
    story.append(p("Figure 1: Processing pipeline. Models only describe frames; the rule "
                   "engine alone decides whether an alert fires.", SMALL))
    story.append(table([
        ["Component", "Responsibility"],
        ["Validation", "Required fields, ISO-8601 timestamp, latitude/longitude ranges, altitude >= 0. "
                       "Bad frames fail before analysis and are reported per frame without stopping the run."],
        ["Dedupe check", "Frames are idempotent by frame_id and checked <i>before</i> analysis, so "
                         "re-delivered frames never pay for model inference."],
        ["Analyzer", "One interface, two implementations: a deterministic caption analyzer (default; "
                     "plurals, clause-scoped negation, hedging gives low confidence) and an "
                     "Ollama VLM adapter returning schema-validated JSON."],
        ["SQLite index", "frames / events / alerts; UTC timestamps; composite indexes for time, zone, "
                         "category, track, and entry queries; WAL mode for file databases."],
        ["Rule engine", "Deterministic rules driven by property_config.json; skips detections below "
                        "the confidence threshold; stores evidence, de-duplication key, and recommendation."],
        ["Context manager", "Groups events into incidents (same track and zone) and links alerts "
                            "by evidence ID, producing a timeline, recommended actions, and follow-up answers. "
                            "Cross-frame context lives in the database, not in model memory."],
        ["LangChain agent", "Optional. Read-only search_events / list_alerts tools with per-thread "
                            "memory; it cannot create alerts."],
    ], [32 * mm, W - 32 * mm]))

    story.append(p("4. Assumptions", H1))
    story += bullets([
        "Video is simulated: each frame has a caption standing in for what a detector would "
        "report, and telemetry is structured JSON. Track IDs come from the simulator.",
        f"Property time zone {cfg.timezone}; timestamps are stored in UTC, and naive inputs are "
        "read as property-local time.",
        f"Restricted zones: {', '.join(sorted(cfg.restricted_zones))}. Quiet hours "
        f"{cfg.quiet_start}-{cfg.quiet_end} (start inclusive, end exclusive). After-hours "
        f"categories: {', '.join(sorted(cfg.after_hours_categories))}. Loitering >= "
        f"{cfg.loiter_seconds} s with gaps <= {cfg.loiter_max_gap_seconds} s. Repeat window "
        f"{cfg.repeat_window_minutes} min. Minimum alert confidence {cfg.min_alert_confidence}.",
        "Uncertainty: hedged captions get a heuristic confidence of 0.4. Detections below the "
        "threshold are indexed and flagged for review in summaries but never raise alerts.",
        "No identification of people; vehicle attributes are 'similar', never a confirmed "
        "identity. The system never issues drone flight commands; recommendations are advisory.",
    ])

    story.append(p("5. Model and tool choices", H1))
    story.append(table([
        ["Choice", "Why", "Trade-off"],
        ["Deterministic caption analyzer as default", "Repeatable demo and tests; no GPU or "
         "download; isolates rule and indexing logic from model noise.",
         "Small vocabulary (misses 'scooter' and 'sedan'; see section 8); not a real detector."],
        ["Qwen3-VL-8B-Instruct via Ollama (optional)", "Open weights (Apache-2.0), runs locally "
         "so frames stay private, follows instructions, returns several attributes in one JSON reply.",
         "Needs suitable hardware; slow on CPU; quality must be measured on our scenes."],
        ["Not CLIP / BLIP alone", "CLIP retrieves but does not describe; BLIP captions but gives "
         "no structured attributes.", "CLIP is a good later addition for semantic search."],
        ["Rules, not an LLM, decide alerts", "Auditable, testable at exact boundaries, no "
         "hallucinated alarms.", "Less flexible; new behaviours need new rules."],
        ["SQLite (WAL), single process", "Zero setup; indexed queries; measured headroom far "
         "above the needs of one drone.", "Single writer; move to Postgres at multi-drone scale."],
        ["LangChain agent (optional)", "Natural-language questions over the same safe, "
         "parameterized tools.", "Answer quality depends on the local LLM; only tested with a fake model."],
    ], [38 * mm, 70 * mm, W - 108 * mm]))

    story.append(PageBreak())
    story.append(p("6. Examples from the demo run", H1))
    story.append(p("Generated live from <font face='Courier'>data/demo_scenario.json</font> at build time.", SMALL))
    story.append(p("6.1 Frame descriptions with telemetry", H2))
    rows = [["Frame", "Local time", "Zone", "GPS / alt", "Description (simulated caption)"]]
    for f in demo["scenario"][:10]:
        rows.append([f["frame_id"], local(datetime.fromisoformat(f["observed_at"]).isoformat(), zone),
                     f["zone"], f"{f['latitude']:.4f}, {f['longitude']:.4f} / {f['altitude_m']:g} m",
                     escape(f["description"])])
    story.append(table(rows, [20 * mm, 24 * mm, 19 * mm, 35 * mm, W - 98 * mm]))

    story.append(p("6.2 Indexed events", H2))
    rows = [["Event", "Local time", "Category / type", "Zone", "Attributes", "Conf."]]
    for e in demo["events"]:
        attrs = ", ".join(f"{k}={v}" for k, v in e["attributes"].items()) or "-"
        conf = f"{e['confidence']:.2f}" if e["confidence"] is not None else "-"
        rows.append([e["event_id"], local(e["observed_at"], zone), f"{e['category']} / {e['event_type']}",
                     e["zone"], escape(attrs), conf])
    story.append(table(rows, [23 * mm, 24 * mm, 26 * mm, 19 * mm, W - 104 * mm, 12 * mm]))

    story.append(p("6.3 Alerts with evidence and recommendations", H2))
    rows = [["Rule / severity", "Message", "Evidence", "Recommendation"]]
    for a in demo["alerts"]:
        rows.append([f"{a['rule_id']}<br/><b>{a['severity']}</b>", escape(a["message"]),
                     ", ".join(a["evidence_event_ids"]), escape(a["recommendation"])])
    story.append(table(rows, [36 * mm, 48 * mm, 22 * mm, W - 106 * mm]))
    story.append(p("Correctly <b>not</b> alerted: frame-004 after-hours (de-duplicated within the same "
                   "quiet window), frame-005/006 (daytime), frame-007 (confidence 0.40 &lt; 0.5), "
                   "frame-008 (animal not configured), frame-010 (negated caption, no detections), "
                   "and the re-delivered frame-003 (skipped before analysis).", SMALL))

    story.append(KeepTogether([p("6.4 Context across frames: summary and recommendations", H2),
                               code(demo["summary"])]))
    story.append(p("6.5 Indexed search", H2))
    truck = "\n".join(f"  {local(e['observed_at'], zone)}  {e['category']} at {e['zone']}  {e['attributes']}"
                      for e in demo["truck"])
    night = "\n".join(f"  {local(e['observed_at'], zone)}  {e['category']} at {e['zone']}  {e['attributes']}"
                      for e in demo["night_vehicles"]) or "  (none)"
    story.append(code(
        f"$ python -m drone_agent --category truck\n{truck}\n\n"
        "$ python -m drone_agent --category vehicle --since 2025-03-09T22:00 --until 2025-03-10T06:00\n"
        f"{night}\n\n$ python -m drone_agent --question \"What happened at the main gate?\"\n"
        f"  {demo['answer_gate']}"
    ))

    story.append(p("7. Testing and validation", H1))
    story.append(p(f"<b>Result:</b> {tests['run']} tests run, {tests['failures']} failures, "
                   f"{tests['errors']} errors, {tests['skipped']} skipped "
                   "(<font face='Courier'>python -m unittest discover -s tests</font>). Fixed timestamps "
                   "and fixtures keep every run repeatable."))
    story.append(table([
        ["Area", "Scenarios validated (including urgent/dynamic events)"],
        ["After-hours", "21:59:59 no / 22:00 yes / 05:59:59 yes / 06:00 no; daytime and unrestricted-zone "
                        "people logged without alert; one alert per subject per quiet window across "
                        "midnight; configured vehicle category alerts, unconfigured animal does not; "
                        "naive timestamps read as local time; case-insensitive zones."],
        ["Loitering", "Below threshold no alert; exactly at threshold one alert with evidence; gap over "
                      "the maximum starts a new session; same track on different days is not a loiter; "
                      "unrestricted zones ignored; a 3-hour continuous track yields exactly one alert."],
        ["Repeat entry", "Second matching entry in window produces a review notice; a third adds no duplicate; "
                         "outside the window, different colour, or presence-only produce nothing."],
        ["Analyzer / VLM", "Plurals, negation ('No people or vehicles'), negation not leaking across "
                           "sentences, vehicle attributes; malformed or invalid VLM JSON raises an error; "
                           "Ollama request carries the image; a missing image is an error, never an empty result."],
        ["Ingestion / storage", "Missing fields, bad timestamp, out-of-range GPS and altitude rejected before "
                                "analysis; duplicate frames skipped without re-analysis; telemetry on events; "
                                "SQL-injection-shaped search terms treated as literals; old database migrated."],
        ["Context / CLI", "Incident timeline links alerts; zone and recommendation follow-ups; out-of-scope "
                          "questions refused; bad frame reported while the run continues (exit 1); "
                          "benchmark reports latency."],
    ], [30 * mm, W - 30 * mm]))

    story.append(p("8. Model evaluation", H1))
    m = ev["category_metrics"]
    story.append(p("An evaluation harness (<font face='Courier'>python -m drone_agent.evaluate</font>) compares "
                   "any analyzer with hand-labelled frames and reports per-category precision, recall, "
                   "F1, attribute accuracy, latency, and per-frame misses and false positives. Below is the "
                   "deterministic analyzer on the 10-item label set. This validates the harness and shows "
                   "the analyzer's vocabulary limits; it is <b>not</b> a VLM result."))
    story.append(table([
        ["Category", "TP", "FP", "FN", "Precision", "Recall", "F1"],
        *[[c, str(v["tp"]), str(v["fp"]), str(v["fn"]), str(v["precision"]), str(v["recall"]), str(v["f1"])]
          for c, v in m.items()],
    ], [30 * mm] + [(W - 30 * mm) / 6] * 6))
    misses = [f"{f['frame_id']}: missed {', '.join(f['misses'])}" for f in ev["per_frame"] if f["misses"]]
    story.append(p(f"Attribute accuracy {ev['attribute_accuracy']} over {ev['attributes_checked']} attributes. "
                   f"Misses: {escape('; '.join(misses)) or 'none'}.", SMALL))
    story.append(p("<b>Qwen3-VL-8B (Ollama) results:</b> " + (
        escape(VLM_RESULTS) if VLM_RESULTS else
        "<b>not run for this submission.</b> No permissioned image set or local model runtime was "
        "available, so no model-accuracy or model-latency claim is made. The adapter is tested with "
        "mocked responses, and the same harness measures it with "
        "<font face='Courier'>--analyzer ollama</font> once images are placed in data/eval_images/.")))

    story.append(p("9. Scalability: measured vs planned", H1))
    story.append(p("<b>Measured</b> (AMD64 Family 25, 12 logical CPUs, Windows 11, Python 3.12.10; mixed "
                   "workload of 80% empty frames, 10% vehicle entries, 10% tracked night-time people; "
                   "excludes model inference):"))
    story.append(table([
        ["Configuration", "Frames", "Frames/s", "p50 ms", "p95 ms"],
        ["File SQLite, rollback journal, synchronous=FULL", "3,000", "221", "-", "6.96"],
        ["File SQLite, WAL, synchronous=NORMAL (default)", "3,000", "2,437", "-", "1.58"],
        ["File SQLite, WAL (CLI benchmark)", "5,000", "1,992", "0.15", "2.49"],
        ["In-memory SQLite", "5,000", "2,762", "0.08", "2.31"],
    ], [80 * mm, 20 * mm, 22 * mm, 24 * mm, 24 * mm]))
    story.append(p("WAL mode alone gave about 11× more throughput on identical code. Rule queries use "
                   "composite indexes and a bounded lookback (loitering looks back only far enough to find "
                   "the start of the session), so their cost per frame does not grow with total history."))
    story.append(p("<b>Planned, not implemented:</b> model inference will dominate (seconds per frame on CPU). "
                   "The plan is to sample keyframes or motion-triggered frames before inference, then add a "
                   "bounded async queue with batched VLM calls and back-pressure metrics, then move to "
                   "Postgres with time partitioning and object storage for images at multi-drone scale, and "
                   "add a vector index only if attribute search stops being enough."))

    story.append(p("10. Limitations and future work", H1))
    story += bullets([
        "Simulated captions instead of real video; the default analyzer has a small fixed vocabulary.",
        "Track IDs come from the simulator; a real system needs a multi-object tracker.",
        "No real VLM accuracy or latency measured yet" + (" beyond section 8." if VLM_RESULTS else "."),
        "Zones are supplied per frame; geofence polygons from GPS would be more robust.",
        "Repeat-entry fetches every match in its window (fine at demo scale; cap or aggregate at scale).",
        "Production gaps: authentication, encryption, access control, audit logging, retention and "
        "privacy controls, and a human review workflow.",
    ])

    story.append(p("11. AI-tool assistance", H1))
    story += bullets([
        "<b>GitHub Copilot (VS Code):</b> drafted the first design and the initial implementation "
        "(analyzer, SQLite index, three rules, context helper, CLI, LangChain tools, 12 tests).",
        "<b>Claude Code (Claude Opus 5.5):</b> reviewed the code against the requirements; fixed two "
        "rule defects (duplicate after-hours alerts across midnight; loitering that summed a track's "
        "whole history and ignored restricted zones); added configuration, recommendations, incident "
        "summaries, structured search, uncertainty gating, per-frame error isolation, WAL with a "
        "benchmark, the evaluation harness, 39 more tests, and this report generator. "
        "It also introduced and then fixed a mistake of its own (regex word boundaries corrupted "
        "by a scripted edit, caught because the demo produced zero events).",
        "<b>Validation:</b> AI output was accepted only after the automated tests, demo output, and "
        "benchmark confirmed it; decisions and their reasons are logged in SYSTEM_DESIGN.md section 13.",
        "<b>My own contribution and review:</b> " + todo(PERSONAL_AI_NOTES, "what you wrote, "
        "reviewed, changed, or verified yourself"),
    ] + ([f"<b>Learning gaps:</b> {escape(LEARNING_GAPS)}"] if LEARNING_GAPS else []))

    story.append(p("12. Reproducing the demo", H1))
    if VIDEO_URL:
        story.append(p(f"Demo video: {escape(VIDEO_URL)}"))
    else:
        story.append(p("A demo video is not included in this submission. Every result in this report "
                       "can be reproduced from the repository in a few minutes:"))
    story.append(code(
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate              # Windows (source .venv/bin/activate elsewhere)\n"
        "python -m pip install -r requirements.txt\n"
        "python -m drone_agent                                   # frames, events, alerts, summary\n"
        "python -m drone_agent --quiet --category truck          # indexed search by category\n"
        "python -m drone_agent --quiet --category vehicle --since 2025-03-09T22:00 --until 2025-03-10T06:00\n"
        "python -m drone_agent --quiet --question \"What should I do?\"\n"
        "python -m drone_agent --scenario data/demo_bad_frames.json --quiet   # error isolation\n"
        "python -m unittest discover -s tests\n"
        "python -m drone_agent --db bench.sqlite --benchmark-frames 5000\n"
        "python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer mock"
    ))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(20 * mm, 10 * mm, "Drone Security Analyst Agent: prototype report")
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="Drone Security Analyst Agent: Report",
                            author=CANDIDATE_NAME or "")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def _wrap(text: str, width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split(" "):
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return lines + [current]


if __name__ == "__main__":
    target = ROOT / "docs" / "REPORT.pdf"
    build(target)
    print(f"Wrote {target}")
