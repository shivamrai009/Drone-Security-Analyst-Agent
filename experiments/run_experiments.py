"""Reproducible experiments behind the numbers in docs/REPORT.pdf.

    python -m pip install -r requirements-docs.txt
    python experiments/run_experiments.py          # ~2 minutes; writes results + figures

Outputs: experiments/results.json and docs/figures/*.png. The report reads
results.json, so every figure and table in it can be regenerated here.

E1  SQLite journaling mode: throughput and alert latency (WAL vs rollback).
E2  Loitering scalability: per-frame cost as one continuous track grows
    (original full-history scan vs bounded search vs reviewed session cache).
E3  Caption-analyzer robustness on adversarial captions (baseline vs reviewed).
E4  End-to-end alert correctness on targeted scenarios (baseline vs reviewed).
E5  Demo-scenario timeline figure (context across frames).
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from baseline import BaselineAlertRules, BaselineTextAnalyzer  # noqa: E402

from drone_agent.analyzer import TextDescriptionAnalyzer  # noqa: E402
from drone_agent.cli import synthetic_frame  # noqa: E402
from drone_agent.config import PropertyConfig  # noqa: E402
from drone_agent.models import Frame  # noqa: E402
from drone_agent.pipeline import DroneSecurityPipeline  # noqa: E402
from drone_agent.rules import AlertRules, _Session  # noqa: E402
from drone_agent.storage import SQLiteIndex  # noqa: E402

FIG_DIR = ROOT / "docs" / "figures"
RESULTS = ROOT / "experiments" / "results.json"

# Validated categorical slots (light mode), see the dataviz palette reference.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[int(q * (len(ordered) - 1))]


# --------------------------------------------------------------------- E1
def e1_journaling(frames: int = 3000, repeats: int = 3) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("rollback", "wal"):
        runs = []
        alert_latencies: list[float] = []
        for _ in range(repeats):
            with tempfile.TemporaryDirectory() as directory:
                index = SQLiteIndex(str(Path(directory) / "e1.sqlite"))
                if mode == "rollback":
                    index.connection.execute("PRAGMA journal_mode=DELETE")
                    index.connection.execute("PRAGMA synchronous=FULL")
                pipeline = DroneSecurityPipeline(TextDescriptionAnalyzer(), index, AlertRules(index))
                latencies = []
                start = datetime(2025, 3, 8, 23, 0)
                began = time.perf_counter()
                for n in range(frames):
                    result = pipeline.process(synthetic_frame(n, start))
                    latencies.append(result["latency_ms"])
                    if result["alerts"]:
                        alert_latencies.append(result["latency_ms"])
                elapsed = time.perf_counter() - began
                index.close()
            runs.append({"fps": frames / elapsed, "p50": statistics.median(latencies),
                         "p95": pct(latencies, 0.95)})
        out[mode] = {
            "frames": frames, "repeats": repeats,
            "fps_median": round(statistics.median(r["fps"] for r in runs), 1),
            "p50_ms": round(statistics.median(r["p50"] for r in runs), 3),
            "p95_ms": round(statistics.median(r["p95"] for r in runs), 3),
            "alert_frame_p50_ms": round(statistics.median(alert_latencies), 3),
            "alert_frame_p95_ms": round(pct(alert_latencies, 0.95), 3),
            "alert_frames": len(alert_latencies),
        }
    out["speedup"] = round(out["wal"]["fps_median"] / out["rollback"]["fps_median"], 1)
    return out


# --------------------------------------------------------------------- E2
class FullHistoryLoitering(AlertRules):
    """Original strategy: re-read the whole track history on every frame."""

    def _session_state(self, event, current):  # type: ignore[override]
        rows = self.index.events_for_track(event["track_id"], event["zone"], "person",
                                           until=event["observed_at"])
        session = self._continuous_session(rows)
        start = datetime.fromisoformat(session[0]["observed_at"])
        alerted = self._sessions.get((event["track_id"], "x"), _Session(start, start, 0)).alerted
        state = _Session(start=start, last_seen=current, frames=len(session), alerted=alerted)
        self._sessions[(event["track_id"], "x")] = state
        return state


class BoundedSearchLoitering(AlertRules):
    """Intermediate strategy: bounded DB search every frame, no cache."""

    def _session_state(self, event, current):  # type: ignore[override]
        self._sessions.pop((event["track_id"], event["zone"].lower()), None)
        previous = getattr(self, "_alerted_flag", False)
        state = super()._session_state(event, current)
        state.alerted = previous
        self._alerted_flag = previous
        return state

    def _create_alert(self, *args, **kwargs):  # type: ignore[override]
        if kwargs.get("rule_id") == "person_loitering":
            self._alerted_flag = True
        return super()._create_alert(*args, **kwargs)


def e2_loitering_scaling(person_frames: int = 3000, bucket: int = 250) -> dict[str, Any]:
    strategies = {
        "Original: full history scan": FullHistoryLoitering,
        "Bounded search, no cache": BoundedSearchLoitering,
        "Reviewed: session cache": AlertRules,
    }
    out: dict[str, Any] = {"person_frames": person_frames, "bucket": bucket, "series": {}}
    start = datetime(2025, 3, 8, 22, 0)
    for name, rules_cls in strategies.items():
        index = SQLiteIndex(":memory:")
        rules = rules_cls(index)
        pipeline = DroneSecurityPipeline(TextDescriptionAnalyzer(), index, rules)
        rule_ms: list[float] = []
        alerts = 0
        for n in range(person_frames):
            frame = {
                "frame_id": f"e2-{n:06d}",
                "observed_at": (start + timedelta(seconds=5 * n)).isoformat(),
                "zone": "main gate",
                "description": "A person remains at the main gate.",
                "track_ids": {"person": "night-loiterer"},
            }
            parsed = Frame.from_mapping(frame)
            analysis = pipeline.analyzer.analyze(parsed)
            events = index.add_frame(parsed, analysis.detections)
            began = time.perf_counter()
            alerts += sum(a["rule_id"] == "person_loitering" for a in rules.evaluate(parsed, events))
            rule_ms.append((time.perf_counter() - began) * 1000)
        index.close()
        points = [
            [i + bucket, round(statistics.median(rule_ms[i:i + bucket]), 4)]
            for i in range(0, person_frames, bucket)
        ]
        out["series"][name] = {"points": points, "loitering_alerts": alerts,
                               "last_bucket_ms": points[-1][1], "first_bucket_ms": points[0][1]}
    return out


# --------------------------------------------------------------------- E3
CAPTIONS: list[tuple[str, set[str]]] = [
    ("A person is standing near the main gate.", {"person"}),
    ("Two people climb over the back fence.", {"person"}),
    ("Two men wait by the main gate.", {"person"}),
    ("A woman walks a dog along the driveway.", {"person", "animal"}),
    ("Three intruders cross the lawn.", {"person"}),
    ("A pedestrian passes the gate.", {"person"}),
    ("No person visible at the gate.", set()),
    ("No people or vehicles visible along the perimeter.", set()),
    ("Nobody is near the garage; no vehicles present.", set()),
    ("The gate is empty without any vehicles.", set()),
    ("No vehicles. A person stands at the gate.", {"person"}),
    ("A blue pickup truck entered the garage.", {"vehicle"}),
    ("Two vehicles are parked in the driveway.", {"vehicle"}),
    ("Several cars line the street outside.", {"vehicle"}),
    ("A grey SUV drove into the lot.", {"vehicle"}),
    ("A motorcycle stops at the main gate.", {"vehicle"}),
    ("A white van and a man are at the gate.", {"person", "vehicle"}),
    ("Deer graze near the back fence.", {"animal"}),
    ("Two dogs run across the lawn.", {"animal"}),
    ("A cat sits on the garage roof.", {"animal"}),
    ("Tree shadows move across the empty driveway.", set()),
    ("Rain falls on the empty parking area.", set()),
]
HEDGED = [
    "Possibly a person near the back fence; the view is unclear.",
    "Something that might be a vehicle is behind the trees.",
    "An unidentified individual appears to be near the gate.",
]


def _categories(analyzer, caption: str) -> tuple[set[str], list]:
    analysis = analyzer.analyze(Frame("c", "2025-03-09T12:00:00+05:30", "gate", caption))
    return {d.category for d in analysis.detections}, analysis.detections


def e3_analyzer() -> dict[str, Any]:
    out: dict[str, Any] = {"captions": len(CAPTIONS), "rows": []}
    for name, analyzer in (("baseline", BaselineTextAnalyzer()), ("reviewed", TextDescriptionAnalyzer())):
        exact = fp = fn = 0
        for caption, expected in CAPTIONS:
            got, _ = _categories(analyzer, caption)
            exact += got == expected
            fp += len(got - expected)
            fn += len(expected - got)
        flagged = sum(
            all(d.confidence is not None and d.confidence < 0.5 for d in _categories(analyzer, c)[1])
            and bool(_categories(analyzer, c)[1])
            for c in HEDGED
        )
        out[name] = {"exact_match": exact, "false_positives": fp, "false_negatives": fn,
                     "hedged_flagged": flagged, "hedged_total": len(HEDGED)}
    for caption, expected in CAPTIONS:
        base, _ = _categories(BaselineTextAnalyzer(), caption)
        new, _ = _categories(TextDescriptionAnalyzer(), caption)
        if base != new or new != expected:
            out["rows"].append({"caption": caption, "expected": sorted(expected),
                                "baseline": sorted(base), "reviewed": sorted(new)})
    return out


# --------------------------------------------------------------------- E4
def _scenario_frames() -> dict[str, tuple[str, list[dict[str, Any]], dict[str, int]]]:
    def f(fid, ts, desc, zone="main gate", track=None):
        frame = {"frame_id": fid, "observed_at": ts, "zone": zone, "description": desc}
        if track:
            frame["track_ids"] = {"person": track}
        return frame

    loiter = [f(f"l{m}", (datetime(2025, 3, 9, 23, 0) + timedelta(minutes=m)).isoformat() + "+05:30",
                "A person remains at the main gate.", track="p-long") for m in range(0, 181, 5)]
    return {
        "S1": ("One intruder seen at 23:30 and 00:30 (same night)",
               [f("a", "2025-03-09T23:30:00+05:30", "A person at the gate.", track="p1"),
                f("b", "2025-03-10T00:30:00+05:30", "A person at the gate.", track="p1")],
               {"after_hours_person": 1}),
        "S2": ("Same person passes the gate at noon on two days",
               [f("a", "2025-03-08T12:00:00+05:30", "A person at the gate.", track="p2"),
                f("b", "2025-03-09T12:00:00+05:30", "A person at the gate.", track="p2")],
               {}),
        "S3": ("Gardener tracked 10 min in the garage (unrestricted)",
               [f("a", "2025-03-09T10:00:00+05:30", "A person in the garage.", "garage", "p3"),
                f("b", "2025-03-09T10:10:00+05:30", "A person in the garage.", "garage", "p3")],
               {}),
        "S4": ("Hedged caption at night: 'possibly a person'",
               [f("a", "2025-03-09T23:00:00+05:30", "Possibly a person; the view is unclear.")],
               {}),
        "S5": ("Negated caption at night: 'no person visible'",
               [f("a", "2025-03-09T23:00:00+05:30", "No person visible at the gate.")],
               {}),
        "S6": ("Plural caption at night: 'two men at the gate'",
               [f("a", "2025-03-09T23:00:00+05:30", "Two men wait by the main gate.")],
               {"after_hours_person": 1}),
        "S7": ("One person loiters 23:00-02:00 (crosses midnight)",
               loiter, {"after_hours_person": 1, "person_loitering": 1}),
    }


def e4_alert_correctness() -> dict[str, Any]:
    rows = []
    totals = {"baseline": {"correct": 0, "false": 0, "missed": 0},
              "reviewed": {"correct": 0, "false": 0, "missed": 0}}
    for sid, (title, frames, expected) in _scenario_frames().items():
        row: dict[str, Any] = {"id": sid, "scenario": title, "expected": expected}
        for name in ("baseline", "reviewed"):
            index = SQLiteIndex(":memory:")
            if name == "baseline":
                pipeline = DroneSecurityPipeline(BaselineTextAnalyzer(), index, BaselineAlertRules(index))
            else:
                pipeline = DroneSecurityPipeline(TextDescriptionAnalyzer(), index,
                                                 AlertRules(index, PropertyConfig()))
            for frame in frames:
                pipeline.process(frame)
            counts: dict[str, int] = {}
            for alert in index.query_alerts():
                counts[alert["rule_id"]] = counts.get(alert["rule_id"], 0) + 1
            index.close()
            rules = set(counts) | set(expected)
            false = sum(max(counts.get(r, 0) - expected.get(r, 0), 0) for r in rules)
            missed = sum(max(expected.get(r, 0) - counts.get(r, 0), 0) for r in rules)
            ok = false == 0 and missed == 0
            totals[name]["correct"] += ok
            totals[name]["false"] += false
            totals[name]["missed"] += missed
            row[name] = {"alerts": counts, "correct": ok, "false": false, "missed": missed}
        rows.append(row)
    return {"rows": rows, "totals": totals, "scenarios": len(rows)}


# --------------------------------------------------------------------- figures
def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def fig_scaling(e2: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=200)
    colors = [ORANGE, AQUA, BLUE]
    for (name, data), color in zip(e2["series"].items(), colors):
        xs = [p[0] for p in data["points"]]
        ys = [p[1] for p in data["points"]]
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", label=name)
        ax.plot(xs[-1], ys[-1], "o", color=color, markersize=5, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
        ax.annotate(f"{ys[-1]:.2f} ms", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    _style(ax)
    ax.set_xlabel("Frames already recorded for the same continuous track", fontsize=8, color=INK_2)
    ax.set_ylabel("Loitering rule cost per frame\n(ms, median, log scale)", fontsize=8, color=INK_2)
    ax.set_xlim(0, e2["person_frames"] * 1.12)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 100)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_timeline(path: Path) -> dict[str, Any]:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    config = PropertyConfig.from_file(ROOT / "data" / "property_config.json")
    index = SQLiteIndex(":memory:", config.timezone)
    pipeline = DroneSecurityPipeline(TextDescriptionAnalyzer(), index, AlertRules(index, config))
    scenario = json.loads((ROOT / "data" / "demo_scenario.json").read_text(encoding="utf-8"))
    for frame in scenario["frames"]:
        pipeline.process(frame)
    events, alerts = index.query_events(), index.query_alerts()
    index.close()

    from drone_agent.config import load_zone
    tz = load_zone(config.timezone)

    def local(ts: str) -> datetime:
        return datetime.fromisoformat(ts).astimezone(tz).replace(tzinfo=None)

    zones = ["garage", "main gate", "back fence"]
    fig, ax = plt.subplots(figsize=(7.0, 2.7), dpi=200)
    # Quiet hours as recessive bands.
    day = datetime(2025, 3, 8, 22, 0)
    while day < datetime(2025, 3, 10, 12, 0):
        ax.axvspan(day, day + timedelta(hours=8), color="#f2f2f2", zorder=0, linewidth=0)
        day += timedelta(days=1)
    ax.text(datetime(2025, 3, 8, 22, 15), 2.62, "quiet hours", fontsize=7, color=INK_2)
    colors = {"person": BLUE, "vehicle": ORANGE, "animal": AQUA}
    for category, color in colors.items():
        pts = [e for e in events if e["category"] == category and e["zone"] in zones]
        for e in pts:
            low = e["confidence"] is not None and e["confidence"] < 0.5
            if low:
                # Surface ring first, then the hollow colored ring on top.
                ax.plot(local(e["observed_at"]), zones.index(e["zone"]), "o", markersize=11,
                        color=SURFACE, markeredgewidth=0, zorder=3)
            ax.plot(local(e["observed_at"]), zones.index(e["zone"]), "o", markersize=8,
                    color=SURFACE if low else color, markeredgecolor=color if low else SURFACE,
                    markeredgewidth=2, zorder=4)
        ax.plot([], [], "o", color=color, markersize=7, label=category)
    ax.plot([], [], "o", color=SURFACE, markeredgecolor=INK_2, markeredgewidth=2, markersize=7,
            label="low confidence (no alert)")
    event_zone = {e["event_id"]: e["zone"] for e in events}
    labels = {"repeated_vehicle_entry": "repeat entry (info)",
              "after_hours_person": "after-hours person (critical)",
              "person_loitering": "loitering 5 min (warning)",
              "after_hours_vehicle": "after-hours vehicle (warning)"}
    offsets = {"after_hours_person": (-6, 14), "person_loitering": (8, -16),
               "repeated_vehicle_entry": (0, 14), "after_hours_vehicle": (0, 14)}
    for a in alerts:
        zone = event_zone[a["evidence_event_ids"][-1]]
        x, y = local(a["created_at"]), zones.index(zone)
        dx, dy = offsets.get(a["rule_id"], (0, 14))
        ax.annotate(labels.get(a["rule_id"], a["rule_id"]), (x, y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, color=INK,
                    ha="right" if dx < 0 else ("left" if dx > 0 else "center"),
                    arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    _style(ax)
    ax.grid(False)
    ax.set_yticks(range(len(zones)), zones)
    ax.set_ylim(-0.6, 2.85)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return {"events": len(events), "alerts": len(alerts)}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if "--figures-only" in sys.argv:  # redraw from saved results, no re-measurement
        saved = json.loads(RESULTS.read_text(encoding="utf-8"))
        fig_scaling(saved["e2_loitering_scaling"], FIG_DIR / "loitering_scaling.png")
        fig_timeline(FIG_DIR / "demo_timeline.png")
        print("figures redrawn from", RESULTS)
        return
    print("E1 journaling ...", flush=True)
    e1 = e1_journaling()
    print("E2 loitering scaling ...", flush=True)
    e2 = e2_loitering_scaling()
    print("E3 analyzer robustness ...", flush=True)
    e3 = e3_analyzer()
    print("E4 alert correctness ...", flush=True)
    e4 = e4_alert_correctness()
    fig_scaling(e2, FIG_DIR / "loitering_scaling.png")
    e5 = fig_timeline(FIG_DIR / "demo_timeline.png")
    results = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "machine": {"processor": platform.processor(), "cpus": os.cpu_count(),
                    "os": f"{platform.system()} {platform.release()}",
                    "python": platform.python_version()},
        "e1_journaling": e1, "e2_loitering_scaling": e2, "e3_analyzer": e3,
        "e4_alert_correctness": e4, "e5_timeline": e5,
    }
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"e1": {k: e1[k] for k in ("speedup",)},
                      "e2": {k: {"first": v["first_bucket_ms"], "last": v["last_bucket_ms"],
                                 "alerts": v["loitering_alerts"]} for k, v in e2["series"].items()},
                      "e3": {k: e3[k] for k in ("baseline", "reviewed")},
                      "e4": e4["totals"]}, indent=2))


if __name__ == "__main__":
    main()
