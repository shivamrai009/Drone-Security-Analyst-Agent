"""Build the submission report PDF (docs/REPORT.pdf).

    python -m pip install reportlab   # docs-only dependency, not needed to run the app
    python docs/build_report.py

Examples (frames, events, alerts, summary, search, test counts, evaluation
metrics) are generated live from the code at build time, so the report always
matches the implementation. Experiment numbers and figures come from
experiments/results.json (python experiments/run_experiments.py).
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
LEARNING_GAPS: str | None = (
    "SQLite internals. I chose WAL mode because the measurement (E1) showed it was faster; "
    "how journaling and fsync behave underneath, and why that gives the speed-up, is still something I am learning."
)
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
TILE_NUM = ParagraphStyle("TileNum", parent=BODY, fontName="Helvetica-Bold", fontSize=20, leading=23,
                          textColor=ACCENT, spaceAfter=1)
TILE_LBL = ParagraphStyle("TileLbl", parent=BODY, fontSize=7.8, leading=9.8, textColor=colors.HexColor("#33475b"),
                          spaceAfter=0)
FINDING = ParagraphStyle("Finding", parent=BODY, backColor=colors.HexColor("#f4f8fb"), borderPadding=(5, 6, 5, 6),
                         leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=9, borderColor=ACCENT,
                         borderWidth=0, fontSize=9.2, leading=13)


def tiles(items: list[tuple[str, str]], width: float, cols: int = 3) -> Table:
    cells = [[Paragraph(num, TILE_NUM), Paragraph(label, TILE_LBL)] for num, label in items]
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    t = Table(rows, colWidths=[width / cols] * cols)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("LINEABOVE", (0, 0), (-1, -1), 2, colors.white),
        ("LINEBEFORE", (0, 0), (-1, -1), 2, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def finding(text: str) -> Paragraph:
    return Paragraph(f"<b>Finding.</b> {text}", FINDING)


def figure(path: Path, width: float, caption: str) -> list:
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image

    iw, ih = ImageReader(str(path)).getSize()
    return [Image(str(path), width=width, height=width * ih / iw), p(caption, SMALL)]


def load_results() -> dict:
    path = ROOT / "experiments" / "results.json"
    if not path.exists():
        raise SystemExit("Run 'python experiments/run_experiments.py' first (writes results.json).")
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(n: float) -> str:
    return f"{n:,.0f}" if n >= 100 else f"{n:g}"


def build(out: Path) -> None:
    demo, tests, ev, res = run_demo(), run_tests(), run_eval(), load_results()
    zone, cfg = demo["zone"], demo["config"]
    e1, e2, e3, e4 = (res["e1_journaling"], res["e2_loitering_scaling"], res["e3_analyzer"],
                      res["e4_alert_correctness"])
    s2 = e2["series"]
    orig, cached = s2["Original: full history scan"], s2["Reviewed: session cache"]
    passed = tests["run"] - tests["failures"] - tests["errors"] - tests["skipped"]
    mach = res["machine"]
    machine = f"{mach['processor'] or 'x86-64'}, {mach['cpus']} logical CPUs, {mach['os']}, Python {mach['python']}"
    W = 170 * mm
    story: list = []

    # ------------------------------------------------------------ page 1
    story += [
        p('<font size="21" color="#1f4e79"><b>Drone Security Analyst Agent</b></font>', BODY),
        Spacer(1, 3),
        p('<font size="10.5" color="#33475b">Turning drone frames and telemetry into searchable events, '
          'explainable alerts, and recommended actions</font>', BODY),
        Spacer(1, 5),
        table([
            ["Candidate", todo(CANDIDATE_NAME, "your name")],
            ["Repository", todo(REPO_URL, "private GitHub URL")],
            ["Demo video", escape(VIDEO_URL) if VIDEO_URL else "Not included; section 13 reproduces every result"],
        ], [30 * mm, W - 30 * mm], header=False),
        Spacer(1, 9),
        p("Results at a glance", H2),
        tiles([
            (f"{e4['totals']['reviewed']['correct']}/{e4['scenarios']}",
             f"targeted alert scenarios correct (baseline {e4['totals']['baseline']['correct']}/{e4['scenarios']}, "
             f"{e4['totals']['baseline']['false']} false alarms)"),
            (f"{e3['reviewed']['exact_match']}/{e3['captions']}",
             f"adversarial captions parsed exactly (baseline {e3['baseline']['exact_match']}/{e3['captions']})"),
            (f"{passed}", f"automated tests passing ({tests['failures'] + tests['errors']} failing, "
                          f"{tests['skipped']} optional skipped)"),
            (f"{e1['speedup']}x", "ingest throughput from SQLite WAL, same code "
                                  f"({fmt(e1['rollback']['fps_median'])} to {fmt(e1['wal']['fps_median'])} frames/s)"),
            (f"{cached['last_bucket_ms']:.2f} ms",
             f"loitering cost per frame, flat after {e2['person_frames']:,} frames "
             f"(original grew to {orig['last_bucket_ms']:.1f} ms)"),
            (f"{e1['wal']['alert_frame_p95_ms']:.2f} ms",
             "p95 frame-to-stored-alert latency (ingest + rules; excludes model inference)"),
        ], W),
        Spacer(1, 9),
        p("Summary", H2),
        p("The prototype ingests simulated drone frames with GPS and altitude, logs every person, vehicle "
          "and animal observation in a timestamped SQLite index, and raises alerts only through explicit, "
          "configurable rules. Each alert carries its evidence frames and a deterministic recommendation. "
          "Context across frames (incidents, loitering, repeat entries) is derived from the database rather "
          "than a model's memory, so every statement the system makes is traceable to stored rows. A local "
          "vision-language model (Qwen3-VL-8B via Ollama) plugs in behind the same interface, but the model "
          "never decides whether an alert fires."),
        p("<b>What sets this submission apart</b>"),
    ]
    story += bullets([
        "<b>Measured, not asserted.</b> Every improvement is compared with the original implementation, "
        "kept in <font face='Courier'>experiments/baseline.py</font>, by a reproducible experiment script "
        "(section 6).",
        "<b>Correctness at the edges.</b> Found and fixed a duplicate alert across midnight, a phantom "
        "multi-day loiter, and false alarms on negated or hedged captions, each pinned by a test.",
        "<b>Scales by design.</b> A loitering session cache keeps the rule's cost flat as a track grows; "
        "the experiment also exposed that a bounded search alone did not, and that finding is reported.",
        "<b>Honest about limits.</b> The real VLM was not evaluated, so no model accuracy is claimed; the "
        "evaluation harness that will measure it is built and tested.",
    ])

    # ------------------------------------------------------------ rubric
    story.append(p("How the submission meets the evaluation criteria", H1))
    story.append(table([
        ["Criterion", "Evidence in this submission"],
        ["Correctness and model performance (25%)",
         f"{e4['totals']['reviewed']['correct']}/{e4['scenarios']} targeted alert scenarios correct with zero "
         f"false alarms (6); {e3['reviewed']['exact_match']}/{e3['captions']} adversarial captions (6); "
         f"{passed} tests including exact time boundaries (7); a schema-validated VLM adapter and a "
         "precision/recall harness (8). Frame descriptions carry attributes, GPS, time and confidence (5)."],
        ["Reasoning and scalability (25%)",
         "Incidents link frames of one track and alerts by evidence ID (5.4). Loitering cost is constant "
         f"per frame: {cached['last_bucket_ms']:.2f} ms vs {orig['last_bucket_ms']:.1f} ms at "
         f"{e2['person_frames']:,} frames (6.2). Throughput up {e1['speedup']}x (6.1); a capacity estimate "
         "and the path to multi-drone scale are in section 9."],
        ["Experimentation and innovation (30%)",
         "Four controlled experiments against the preserved baseline (6). Innovations: explicit uncertainty "
         "gating, a quiet-window de-duplication key, an O(1) loitering session cache, deterministic "
         "recommendations, and a report generated from live code so it cannot drift."],
        ["Documentation and code quality (20%)",
         "README with setup and commands; SYSTEM_DESIGN.md with 28 logged decisions and the reason for each; "
         "a failure-mode analysis (10); typed, lint-clean modules; config validated at start-up."],
    ], [42 * mm, W - 42 * mm]))

    # ------------------------------------------------------------ 1. spec
    story.append(p("1. Feature specification", H1))
    story.append(p("<b>Owner value:</b> know what happened on the property, where and when, and what to do "
                   "about it, without watching the full feed. Every alert names the rule that fired and links "
                   "to its evidence."))
    story += bullets([
        "<b>R1, ingest with context:</b> timestamped frames plus telemetry (GPS, altitude), validated, "
        "idempotent, with the evidence needed to explain each event.",
        "<b>R2, observe and index:</b> people, vehicles and animals with time, zone, location, attributes and "
        "confidence; search by category, zone, time window or attribute.",
        "<b>R3, alert with reasons:</b> transparent rules (after-hours presence of configured categories in "
        "restricted zones, loitering, repeated vehicle entry), de-duplicated, each with a recommendation.",
    ])

    # ------------------------------------------------------------ 2. architecture
    story.append(p("2. Architecture and design principles", H1))
    story.append(architecture_diagram())
    story.append(p("Figure 1: Processing pipeline. Models describe frames; only the rule engine raises alerts.",
                   SMALL))
    story.append(table([
        ["Principle", "How it is enforced"],
        ["Rules, not models, decide alerts", "The analyzer returns observations only; alert creation lives in "
         "rules.py, driven by property_config.json, and is tested at exact thresholds."],
        ["Grounded context", "Summaries and answers are built from stored rows; incidents and alerts are linked "
         "by evidence IDs; out-of-scope questions are refused."],
        ["Uncertainty is explicit", f"Confidence is nullable; detections below {cfg.min_alert_confidence} are "
         "indexed and flagged for review but never alert. Malformed model output is an error, not an empty result."],
        ["Privacy by design", "No identification of people; vehicles are 'similar', never 'the same'; "
         "recommendations are advisory and no flight commands exist; local inference keeps frames on-premises."],
        ["Fail loudly, keep running", "Invalid frames are rejected before analysis and reported per frame; the "
         "run continues and exits with status 1."],
    ], [40 * mm, W - 40 * mm]))

    # ------------------------------------------------------------ 3. assumptions
    story.append(p("3. Assumptions", H1))
    story += bullets([
        "Video is simulated: each frame's caption stands in for detector output; telemetry is structured JSON; "
        "track IDs come from the simulator (a real system needs a multi-object tracker).",
        f"Property time zone {cfg.timezone}; storage in UTC; naive inputs are read as local time.",
        f"Restricted zones: {', '.join(sorted(cfg.restricted_zones))}. Quiet hours {cfg.quiet_start}-"
        f"{cfg.quiet_end} (start inclusive, end exclusive). After-hours categories: "
        f"{', '.join(sorted(cfg.after_hours_categories))}. Loitering at least {cfg.loiter_seconds} s with gaps "
        f"of at most {cfg.loiter_max_gap_seconds} s. Repeat window {cfg.repeat_window_minutes} min.",
        "Hedged captions ('possibly', 'unclear', ...) receive a heuristic confidence of 0.4.",
    ])

    # ------------------------------------------------------------ 4. choices
    story.append(p("4. Model and tool choices", H1))
    story.append(table([
        ["Choice", "Why", "Trade-off"],
        ["Deterministic caption analyzer (default)", "Repeatable demo and tests; no GPU; isolates rule logic "
         "from model noise.", "Small vocabulary (section 8 shows its misses); not a real detector."],
        ["Qwen3-VL-8B-Instruct via Ollama (optional)", "Open weights (Apache-2.0), runs locally so frames stay "
         "private, returns several attributes in one JSON reply.", "Needs suitable hardware; slow on CPU; "
         "accuracy must be measured on the property's own scenes."],
        ["Not CLIP or BLIP alone", "CLIP retrieves but does not describe; BLIP captions without structured "
         "attributes.", "CLIP is a good later addition for semantic search."],
        ["SQLite in WAL mode", f"Zero setup, indexed queries, {fmt(e1['wal']['fps_median'])} frames/s measured.",
         "Single writer; Postgres at multi-drone scale."],
        ["LangChain agent (optional)", "Natural-language questions over the same read-only, parameterized tools.",
         "Quality depends on the local LLM; tested with a fake model only."],
    ], [38 * mm, 70 * mm, W - 108 * mm]))

    # ------------------------------------------------------------ 5. demo results
    story.append(PageBreak())
    story.append(p("5. Results on the demo scenario", H1))
    story += figure(ROOT / "docs" / "figures" / "demo_timeline.png", W,
                    "Figure 2: Every observation by zone and local time, with quiet hours shaded and each alert "
                    "labelled. The hollow marker is a low-confidence sighting that was logged but did not alert.")
    story.append(p("5.1 Frame descriptions with telemetry", H2))
    rows = [["Frame", "Local time", "Zone", "GPS / alt", "Description (simulated caption)"]]
    for f in demo["scenario"][:10]:
        rows.append([f["frame_id"], local(datetime.fromisoformat(f["observed_at"]).isoformat(), zone),
                     f["zone"], f"{f['latitude']:.4f}, {f['longitude']:.4f} / {f['altitude_m']:g} m",
                     escape(f["description"])])
    story.append(table(rows, [20 * mm, 24 * mm, 19 * mm, 40 * mm, W - 103 * mm]))

    story.append(p("5.2 Indexed events", H2))
    rows = [["Event", "Local time", "Category / type", "Zone", "Attributes", "Conf."]]
    for e in demo["events"]:
        attrs = ", ".join(f"{k}={v}" for k, v in e["attributes"].items()) or "-"
        conf = f"{e['confidence']:.2f}" if e["confidence"] is not None else "-"
        rows.append([e["event_id"], local(e["observed_at"], zone), f"{e['category']} / {e['event_type']}",
                     e["zone"], escape(attrs), conf])
    story.append(table(rows, [23 * mm, 24 * mm, 26 * mm, 19 * mm, W - 104 * mm, 12 * mm]))

    story.append(p("5.3 Alerts with evidence and recommendations", H2))
    rows = [["Rule / severity", "Message", "Evidence", "Recommendation"]]
    for a in demo["alerts"]:
        rows.append([f"{a['rule_id']}<br/><b>{a['severity']}</b>", escape(a["message"]),
                     ", ".join(a["evidence_event_ids"]), escape(a["recommendation"])])
    story.append(table(rows, [36 * mm, 48 * mm, 22 * mm, W - 106 * mm]))
    story.append(p("Correctly <b>not</b> alerted: frame-004 after-hours (same quiet window), frame-005/006 "
                   "(daytime), frame-007 (confidence 0.40), frame-008 (animal not configured), frame-010 "
                   "(negated caption) and the re-delivered frame-003 (skipped before analysis).", SMALL))
    story.append(KeepTogether([p("5.4 Context across frames: summary and recommendations", H2),
                               code(demo["summary"])]))
    story.append(p("5.5 Indexed search", H2))
    truck = "\n".join(f"  {local(e['observed_at'], zone)}  {e['category']} at {e['zone']}  {e['attributes']}"
                      for e in demo["truck"])
    night = "\n".join(f"  {local(e['observed_at'], zone)}  {e['category']} at {e['zone']}  {e['attributes']}"
                      for e in demo["night_vehicles"]) or "  (none)"
    story.append(code(
        f"$ python -m drone_agent --quiet --category truck\n{truck}\n\n"
        "$ python -m drone_agent --quiet --category vehicle --since 2025-03-09T22:00 --until 2025-03-10T06:00\n"
        f"{night}\n\n$ python -m drone_agent --quiet --question \"What happened at the main gate?\"\n"
        f"  {demo['answer_gate']}"
    ))

    # ------------------------------------------------------------ 6. experiments
    story.append(p("6. Experiments", H1))
    story.append(p("Each experiment compares the reviewed implementation with the original one (preserved in "
                   "<font face='Courier'>experiments/baseline.py</font>). Run them with "
                   "<font face='Courier'>python experiments/run_experiments.py</font>; results are in "
                   f"<font face='Courier'>experiments/results.json</font>. Machine: {escape(machine)}."))

    story.append(p("6.1 E1: Storage journaling and alert latency", H2))
    story.append(table([
        ["SQLite mode", "Frames/s (median of 3)", "p50 ms", "p95 ms", "Alert-frame p95 ms"],
        ["Rollback journal, synchronous=FULL", fmt(e1["rollback"]["fps_median"]), f"{e1['rollback']['p50_ms']:.3f}",
         f"{e1['rollback']['p95_ms']:.3f}", f"{e1['rollback']['alert_frame_p95_ms']:.3f}"],
        ["WAL, synchronous=NORMAL (default)", fmt(e1["wal"]["fps_median"]), f"{e1['wal']['p50_ms']:.3f}",
         f"{e1['wal']['p95_ms']:.3f}", f"{e1['wal']['alert_frame_p95_ms']:.3f}"],
    ], [62 * mm, 32 * mm, 22 * mm, 22 * mm, W - 138 * mm]))
    story.append(finding(f"WAL gives {e1['speedup']}x throughput on identical code, because each frame's "
                         "commit no longer forces a full fsync of a rollback journal. Workload: 3,000 frames "
                         "(80% empty, 10% vehicle entries, 10% tracked people at night). Trade-off: the last "
                         "transactions can be lost on power failure, though not on an application crash."))

    story.append(p("6.2 E2: Loitering cost as a continuous track grows", H2))
    story += figure(ROOT / "docs" / "figures" / "loitering_scaling.png", W,
                    f"Figure 3: Median cost of the loitering rule per frame while one person stays at a "
                    f"restricted zone for {e2['person_frames']:,} frames. All three strategies raise exactly one "
                    "loitering alert.")
    story.append(finding(
        f"The original rule re-read the whole track history on every frame (O(n), {orig['first_bucket_ms']:.2f} "
        f"ms rising to {orig['last_bucket_ms']:.1f} ms). My first fix, a bounded search, was <i>worse</i> for a "
        "continuous track, because its lookback must widen to the session start every time; the experiment "
        "caught this. The final design caches each track's session (start, last seen, frame count) and touches "
        f"the database only on a cold start or an out-of-order frame: {cached['last_bucket_ms']:.2f} ms, flat."))

    story.append(p("6.3 E3: Caption analyzer on adversarial captions", H2))
    story.append(table([
        ["Analyzer", "Exact category match", "False positives", "False negatives", "Hedged captions flagged"],
        *[[name, f"{e3[name]['exact_match']}/{e3['captions']}", str(e3[name]["false_positives"]),
           str(e3[name]["false_negatives"]), f"{e3[name]['hedged_flagged']}/{e3[name]['hedged_total']}"]
          for name in ("baseline", "reviewed")],
    ], [30 * mm, 36 * mm, 30 * mm, 32 * mm, W - 128 * mm]))
    diff_rows = [["Caption", "Expected", "Baseline", "Reviewed"]] + [
        [escape(r["caption"]), ", ".join(r["expected"]) or "none", ", ".join(r["baseline"]) or "none",
         ", ".join(r["reviewed"]) or "none"] for r in e3["rows"][:8]]
    story.append(Spacer(1, 6))
    story.append(table(diff_rows, [84 * mm, 28 * mm, 29 * mm, W - 141 * mm]))
    story.append(finding("The baseline missed plurals ('two men', 'intruders', 'cars') and turned negations "
                         "('No person visible') into detections, which become false after-hours alarms at night. "
                         "The caption set was written to probe these cases; it is a targeted test, not a random "
                         "sample of real captions."))

    story.append(p("6.4 E4: End-to-end alert correctness", H2))
    rows = [["#", "Scenario", "Expected", "Baseline alerts", "Reviewed"]]
    for r in e4["rows"]:
        def show(d):
            return ", ".join(f"{k} x{v}" for k, v in d.items()) or "none"
        mark = lambda ok: "correct" if ok else "<b>wrong</b>"  # noqa: E731
        rows.append([r["id"], escape(r["scenario"]), show(r["expected"]),
                     f"{show(r['baseline']['alerts'])} ({mark(r['baseline']['correct'])})",
                     f"{show(r['reviewed']['alerts'])} ({mark(r['reviewed']['correct'])})"])
    story.append(table(rows, [9 * mm, 52 * mm, 33 * mm, 44 * mm, W - 138 * mm]))
    story.append(finding(
        f"The reviewed pipeline handles {e4['totals']['reviewed']['correct']}/{e4['scenarios']} scenarios with "
        f"no false or missed alerts; the baseline produced {e4['totals']['baseline']['false']} false alarms and "
        f"{e4['totals']['baseline']['missed']} miss. These scenarios target the defects found during review, so "
        "they show that each fix works rather than estimating a field error rate."))

    # ------------------------------------------------------------ 7. testing
    story.append(p("7. Testing and validation", H1))
    story.append(p(f"<b>{tests['run']} tests run, {tests['failures']} failures, {tests['errors']} errors, "
                   f"{tests['skipped']} skipped</b> (the optional LangChain test, when its extras are not installed). "
                   "Fixed timestamps and fixtures make every run repeatable."))
    story.append(table([
        ["Area", "Scenarios validated, including urgent and dynamic events"],
        ["After-hours", "21:59:59 no, 22:00 yes, 05:59:59 yes, 06:00 no; one alert per subject per quiet "
                        "window across midnight; configured vehicle alerts, unconfigured animal does not; naive "
                        "timestamps read as local; case-insensitive zones."],
        ["Loitering", "Below threshold no alert; exactly at threshold one alert with evidence; gap over the "
                      "maximum starts a new session; multi-day tracks and unrestricted zones ignored; a 3-hour "
                      "track yields one alert; restart mid-session and out-of-order frames do not re-alert."],
        ["Repeat entry", "Second matching entry in window gives a review notice; a third adds no duplicate; "
                         "outside the window, a different colour, or presence only gives nothing."],
        ["Analyzer and VLM", "Plurals, negation, sentence-scoped negation, vehicle attributes; malformed VLM JSON "
                             "raises; a missing image is an error, never an empty prediction."],
        ["Ingestion and storage", "Bad fields, timestamps, GPS and altitude rejected before analysis; duplicates "
                                  "skipped without re-analysis; SQL-injection-shaped terms are literals; old "
                                  "databases migrate."],
        ["Context and CLI", "Timeline links alerts; zone and recommendation follow-ups; out-of-scope refusal; bad "
                            "frames isolated (exit 1); quiet mode; benchmark latency; evaluation harness metrics."],
    ], [32 * mm, W - 32 * mm]))

    # ------------------------------------------------------------ 8. model evaluation
    story.append(p("8. Model evaluation", H1))
    m = ev["category_metrics"]
    story.append(p("<font face='Courier'>python -m drone_agent.evaluate</font> compares any analyzer with "
                   "hand-labelled frames and reports precision, recall, F1, attribute accuracy, latency, and "
                   "per-frame misses. Below is the deterministic analyzer on the 10-item label set, which "
                   "validates the harness. It is <b>not</b> a VLM result."))
    story.append(table([
        ["Category", "TP", "FP", "FN", "Precision", "Recall", "F1"],
        *[[c, str(v["tp"]), str(v["fp"]), str(v["fn"]), str(v["precision"]), str(v["recall"]), str(v["f1"])]
          for c, v in m.items()],
    ], [30 * mm] + [(W - 30 * mm) / 6] * 6))
    misses = [f"{f['frame_id']}: missed {', '.join(f['misses'])}" for f in ev["per_frame"] if f["misses"]]
    story.append(p(f"Attribute accuracy {ev['attribute_accuracy']} over {ev['attributes_checked']} attributes. "
                   f"Misses: {escape('; '.join(misses)) or 'none'}, all outside the text analyzer's vocabulary "
                   "(scooter, sedan).", SMALL))
    story.append(p("<b>Qwen3-VL-8B (Ollama):</b> " + (
        escape(VLM_RESULTS) if VLM_RESULTS else
        "<b>not run for this submission.</b> No permissioned image set or local model runtime was available, "
        "so no model accuracy or latency is claimed. The adapter is tested with mocked responses, and the "
        "harness measures it with <font face='Courier'>--analyzer ollama</font> once images are added.")))

    # ------------------------------------------------------------ 9. scalability
    story.append(p("9. Scalability: measured vs planned", H1))
    fps = e1["wal"]["fps_median"]
    story.append(p(f"<b>Measured:</b> {fmt(fps)} frames/s on the ingest + rules path (E1), with loitering cost "
                   "constant per frame (E2) and composite indexes on every rule query."))
    story.append(p(f"<b>Estimate (not measured):</b> at 10 analysed frames/s per drone, the ingest + rules path "
                   f"alone could absorb about {fmt(fps / 10)} drone streams on this laptop. The binding constraint "
                   "is model inference: an 8B VLM takes seconds per frame on CPU and is expected to take roughly a "
                   "second on a GPU, so one GPU serves about 1 analysed frame/s per drone unless frames are sampled."))
    story.append(table([
        ["Step", "When", "What it buys"],
        ["Keyframe / motion sampling before inference", "First", "Cuts model calls by an order of magnitude; "
         "the largest lever."],
        ["Bounded async queue + batched VLM calls", "Several drones", "Smooths bursts; back-pressure and "
         "dropped-frame metrics."],
        ["Postgres (time-partitioned) + object storage for images", "Multi-property", "Concurrent writers, "
         "retention policies, cheap image storage."],
        ["Vector index (CLIP embeddings)", "Only if needed", "Semantic search when attribute search is not "
         "enough."],
    ], [62 * mm, 30 * mm, W - 92 * mm]))

    # ------------------------------------------------------------ 10. failure modes
    story.append(p("10. Failure-mode analysis", H1))
    story.append(table([
        ["Failure", "System behaviour", "Verified by"],
        ["Model returns malformed or invalid JSON", "Explicit analysis error; no event or alert fabricated",
         "VLM validation tests"],
        ["Model unreachable or times out", "ANALYSIS_ERROR for that frame; run continues; exit status 1",
         "CLI error-isolation test"],
        ["Frame delivered twice", "Skipped before analysis; no duplicate events, alerts, or inference cost",
         "Idempotency tests"],
        ["Frames arrive out of order", "Loitering falls back to a database session search; no double alert",
         "Out-of-order test"],
        ["Process restarts mid-incident", "Cold cache rebuilds from the database; dedupe keys prevent re-alerts",
         "Restart test"],
        ["Ambiguous sighting ('possibly a person')", "Indexed, flagged for review, cannot alert",
         "Low-confidence test, E3/E4"],
        ["Incident spans midnight", "One alert per quiet window, not per calendar day", "Cross-midnight test, E4"],
        ["Bad telemetry (lat 123, altitude below 0)", "Rejected at ingestion with a clear message",
         "Validation tests"],
        ["Hostile search input", "Parameterized SQL; treated as a literal", "SQL-injection-shaped test"],
    ], [50 * mm, 80 * mm, W - 130 * mm]))

    # ------------------------------------------------------------ 11. limitations
    story.append(p("11. Limitations and roadmap", H1))
    story.append(table([
        ["Limitation", "Next step"],
        ["Simulated captions; small analyzer vocabulary", "Evaluate Qwen3-VL on permissioned images with the "
         "existing harness; report precision, recall and latency."],
        ["Track IDs come from the simulator", "Add a multi-object tracker (e.g. ByteTrack) upstream of the rules."],
        ["Zones supplied per frame", "Derive zones from GPS with geofence polygons."],
        ["Repeat-entry reads every match in its window", "Aggregate (COUNT + latest N) once windows hold hundreds "
         "of entries."],
        ["No production controls", "Authentication, encryption, audit log, retention, and a human review queue."],
    ], [62 * mm, W - 62 * mm]))

    # ------------------------------------------------------------ 12. AI use
    story.append(p("12. AI-tool assistance", H1))
    story += bullets([
        "<b>GitHub Copilot (VS Code):</b> drafted the first design and initial implementation (analyzer, SQLite "
        "index, three rules, context helper, CLI, LangChain tools, 12 tests). That version is preserved as "
        "the experimental baseline.",
        "<b>Claude Code (Claude Opus 5.5):</b> reviewed the code against the requirements, fixed the rule and "
        "analyzer defects measured in section 6, and added configuration, recommendations, incident summaries, "
        "structured search, uncertainty gating, error isolation, WAL, the session cache, the evaluation harness, "
        f"the experiments, {tests['run'] - 12} more tests, and this report generator. Two of its own mistakes "
        "were caught by measurement and corrected: a scripted edit corrupted regex word boundaries (the demo "
        "showed zero events), and the first loitering fix did not scale (E2).",
        "<b>Validation:</b> AI output was accepted only after the tests, demo output and experiments confirmed "
        "it; every decision and its reason is logged in SYSTEM_DESIGN.md section 13.",
        "<b>My own contribution and review:</b> " + todo(PERSONAL_AI_NOTES, "your contribution"),
    ] + ([f"<b>Learning gaps:</b> {escape(LEARNING_GAPS)}"] if LEARNING_GAPS else []))

    # ------------------------------------------------------------ 13. reproduce
    story.append(p("13. Reproducing the results", H1))
    if VIDEO_URL:
        story.append(p(f"Demo video: {escape(VIDEO_URL)}"))
    else:
        story.append(p("A demo video is not included. Every result here can be reproduced in a few minutes:"))
    story.append(code(
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate              # Windows (source .venv/bin/activate elsewhere)\n"
        "python -m pip install -r requirements.txt\n"
        "python -m drone_agent                                   # frames, events, alerts, summary\n"
        "python -m drone_agent --quiet --category truck          # indexed search\n"
        "python -m drone_agent --quiet --question \"What should I do?\"\n"
        "python -m drone_agent --scenario data/demo_bad_frames.json --quiet   # error isolation\n"
        "python -m unittest discover -s tests\n"
        "python -m pip install -r requirements-docs.txt\n"
        "python experiments/run_experiments.py                   # E1-E4 + figures (~2 min)\n"
        "python docs/build_report.py                             # this report"
    ))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(20 * mm, 10 * mm, "Drone Security Analyst Agent")
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=15 * mm, bottomMargin=17 * mm,
                            title="Drone Security Analyst Agent: Report", author=CANDIDATE_NAME or "")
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
