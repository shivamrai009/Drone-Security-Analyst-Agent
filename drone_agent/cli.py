from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import URLError

from .analyzer import OllamaVisionAnalyzer, TextDescriptionAnalyzer
from .config import PropertyConfig, load_zone
from .context import SecurityAnalyst
from .pipeline import DroneSecurityPipeline
from .rules import AlertRules
from .storage import SQLiteIndex

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_scenario(path: str) -> list[dict[str, object]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list):
        raise ValueError("Scenario JSON must contain a 'frames' array")
    return frames


def build_pipeline(
    database_path: str,
    analyzer_name: str,
    model: str,
    config: PropertyConfig | str | None = None,
) -> tuple[DroneSecurityPipeline, SQLiteIndex]:
    if isinstance(config, str):  # backwards compatible: a bare timezone name
        config = PropertyConfig(timezone=config)
    config = config or PropertyConfig()
    index = SQLiteIndex(database_path, config.timezone)
    analyzer = (
        TextDescriptionAnalyzer()
        if analyzer_name == "mock"
        else OllamaVisionAnalyzer(model=model)
    )
    return DroneSecurityPipeline(analyzer, index, AlertRules(index, config)), index


def synthetic_frame(number: int, start: datetime) -> dict[str, object]:
    """Mixed workload: 80% empty frames, 10% vehicle entries, 10% tracked people.

    People are spread over a few tracks at a restricted zone at night so the
    after-hours, loitering and repeat-entry rules all execute during the run.
    """
    observed_at = (start + timedelta(seconds=number)).isoformat()
    frame: dict[str, object] = {
        "frame_id": f"bench-{number:07d}",
        "observed_at": observed_at,
        "zone": "perimeter",
        "description": "No objects visible in this simulated frame.",
        "latitude": 18.5204,
        "longitude": 73.8567,
        "altitude_m": 20.0,
    }
    if number % 10 == 3:
        frame.update(zone="garage", description="A white van entered the garage.")
    elif number % 10 == 7:
        frame.update(
            zone="main gate",
            description="A person is standing near the main gate.",
            track_ids={"person": f"bench-person-{(number // 600) % 5}"},
        )
    return frame


def run_benchmark(pipeline: DroneSecurityPipeline, frame_count: int) -> dict[str, object]:
    start = datetime(2025, 3, 8, 23, 0)
    latencies: list[float] = []
    started = time.perf_counter()
    alerts = 0
    for number in range(frame_count):
        result = pipeline.process(synthetic_frame(number, start))
        latencies.append(result["latency_ms"])
        alerts += len(result["alerts"])
    elapsed = time.perf_counter() - started
    latencies.sort()
    report = {
        "frames": frame_count,
        "elapsed_seconds": round(elapsed, 3),
        "frames_per_second": round(frame_count / elapsed, 2) if elapsed else None,
        "latency_ms_p50": round(statistics.median(latencies), 3),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 3),
        "latency_ms_max": round(latencies[-1], 3),
        "alerts_created": alerts,
        "workload": "80% empty / 10% vehicle entry / 10% tracked person at night",
        "scope": "single-process SQLite + text analyzer; excludes VLM inference",
    }
    print(json.dumps(report, indent=2))
    return report


def print_result(result: dict[str, object], zone_info) -> None:
    if result["duplicate"]:
        print(f"FRAME {result['frame_id']} already indexed; skipped (idempotent)")
        return
    print(f"FRAME {result['frame_id']} {result['caption']}")
    for event in result["events"]:
        local_time = datetime.fromisoformat(event["observed_at"]).astimezone(zone_info)
        attributes = ", ".join(f"{k}={v}" for k, v in event["attributes"].items())
        detail = f" ({attributes})" if attributes else ""
        where = event["zone"]
        if event.get("latitude") is not None:
            where += f" @{event['latitude']:.4f},{event['longitude']:.4f} alt {event['altitude_m']:g}m"
        confidence = (
            f" conf={event['confidence']:.2f}" if event.get("confidence") is not None else ""
        )
        print(
            f"  EVENT {local_time:%Y-%m-%d %H:%M %Z} {event['category']}/{event['event_type']} "
            f"at {where}{detail}{confidence} [event={event['event_id']}]"
        )
    for alert in result["alerts"]:
        print(f"  ALERT [{alert['severity']}] {alert['rule_id']}: {alert['message']}")
        print(f"        evidence={alert['evidence_event_ids']}")
        print(f"        recommend: {alert['recommendation']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drone security analyst prototype")
    parser.add_argument("--scenario", default=str(DATA_DIR / "demo_scenario.json"))
    parser.add_argument(
        "--config",
        default=str(DATA_DIR / "property_config.json"),
        help="Property policy JSON (zones, quiet hours, thresholds)",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite path or :memory:")
    parser.add_argument("--analyzer", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--model", default="qwen3-vl:8b")
    parser.add_argument("--timezone", help="Override the config's IANA property timezone")
    parser.add_argument("--agent", action="store_true", help="Use the optional LangChain Q&A agent")
    parser.add_argument("--agent-model", default="qwen3:8b")
    parser.add_argument("--question", help="Ask a follow-up question about indexed events")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Ingest silently; print only search results / the answer (errors still shown)",
    )
    search = parser.add_argument_group("structured search (parameterized SQL)")
    search.add_argument("--category", help="person, vehicle, animal, truck, car")
    search.add_argument("--zone")
    search.add_argument("--since", help="ISO-8601; naive values use the property timezone")
    search.add_argument("--until", help="ISO-8601; naive values use the property timezone")
    parser.add_argument(
        "--benchmark-frames",
        type=int,
        help="Ingest this many synthetic mixed-workload frames and report throughput",
    )
    args = parser.parse_args(argv)
    if args.benchmark_frames is not None and args.benchmark_frames < 1:
        parser.error("--benchmark-frames must be a positive integer")

    try:
        config = PropertyConfig.from_file(args.config)
        if args.timezone:
            config = PropertyConfig.from_mapping({**config.__dict__, "timezone": args.timezone})
    except (OSError, ValueError) as exc:
        parser.error(f"invalid config: {exc}")

    pipeline, index = build_pipeline(args.db, args.analyzer, args.model, config)
    zone_info = load_zone(config.timezone)
    errors = 0
    try:
        if args.benchmark_frames:
            run_benchmark(pipeline, args.benchmark_frames)
            return 0

        for number, frame in enumerate(load_scenario(args.scenario)):
            try:
                result = pipeline.process(frame)
            except (ValueError, OSError, URLError) as exc:
                # One bad frame or model failure is reported, never silently
                # turned into "no detections", and does not stop the run.
                errors += 1
                frame_id = frame.get("frame_id", f"#{number}") if isinstance(frame, dict) else f"#{number}"
                print(f"ANALYSIS_ERROR frame={frame_id}: {exc}", file=sys.stderr)
                continue
            if not args.quiet:
                print_result(result, zone_info)

        analyst = SecurityAnalyst(index, min_confidence=config.min_alert_confidence)
        if not args.quiet:
            print(f"\nFRAME INDEX {len(index.query_frames())} frames")
            print(f"SUMMARY {analyst.summarize()}")

        if any((args.category, args.zone, args.since, args.until)):
            results = index.query_events(
                category=args.category, zone=args.zone, since=args.since, until=args.until
            )
            print(f"\nQUERY category={args.category} zone={args.zone} since={args.since} until={args.until}")
            print(f"RESULTS {len(results)}")
            for event in results:
                local_time = datetime.fromisoformat(event["observed_at"]).astimezone(zone_info)
                print(f"  {local_time:%Y-%m-%d %H:%M} {event['category']} at {event['zone']} "
                      f"{event['attributes']} [frame={event['frame_id']}]")

        searched = any((args.category, args.zone, args.since, args.until))
        # Answer a question when asked, or show the default one in a plain demo run.
        if args.question or not searched:
            question = args.question or "What objects were observed?"
            if args.agent:
                from .langchain_agent import ask_security_agent, create_security_agent

                agent = create_security_agent(index, model=args.agent_model)
                print(f"\nQ: {question}\nAGENT {ask_security_agent(agent, question)}")
            else:
                print(f"\nQ: {question}\nANSWER {analyst.answer(question)}")
        if errors:
            print(f"\n{errors} frame(s) failed analysis; see ANALYSIS_ERROR lines.", file=sys.stderr)
        return 1 if errors else 0
    finally:
        index.close()


if __name__ == "__main__":
    raise SystemExit(main())
