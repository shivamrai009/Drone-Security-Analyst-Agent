"""Evaluate a frame analyzer against hand-labelled frames.

Usage:
    python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer ollama
    python -m drone_agent.evaluate --labels data/vlm_eval_labels.json --analyzer mock

The mock run only checks that the harness works: the text analyzer reads the
same captions the labels were written from. Model-performance numbers in a
report must come from an ``--analyzer ollama`` run on real, permissioned images.

Label file shape::

    {"items": [{
        "frame": {"frame_id": "...", "observed_at": "...", "zone": "...",
                  "description": "...", "image_path": "data/eval_images/x.jpg"},
        "expected": {"categories": ["vehicle"],
                     "attributes": {"vehicle": {"color": "blue", "type": "pickup truck"}}}
    }]}
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError

from .analyzer import FrameAnalyzer, OllamaVisionAnalyzer, TextDescriptionAnalyzer
from .models import Frame

CATEGORIES = ("person", "vehicle", "animal")


def _matches(expected: str, predicted: str | None) -> bool:
    """Lenient attribute match: case-insensitive, either string contains the other."""
    if predicted is None:
        return False
    a, b = expected.strip().lower(), predicted.strip().lower()
    return a == b or a in b or b in a


def evaluate(analyzer: FrameAnalyzer, items: list[dict[str, Any]], base_dir: Path) -> dict[str, Any]:
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CATEGORIES}
    attribute_hits = attribute_total = 0
    latencies: list[float] = []
    per_frame: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for item in items:
        frame_data = dict(item["frame"])
        image_path = frame_data.get("image_path")
        if image_path and not Path(image_path).is_absolute():
            frame_data["image_path"] = str(base_dir / image_path)
        frame = Frame.from_mapping(frame_data)
        expected = item.get("expected", {})
        expected_categories = set(expected.get("categories", []))

        started = time.perf_counter()
        try:
            analysis = analyzer.analyze(frame)
        except (ValueError, OSError, URLError) as exc:
            errors.append({"frame_id": frame.frame_id, "error": str(exc)})
            # A failed analysis counts every expected object as missed.
            for category in expected_categories & set(CATEGORIES):
                counts[category]["fn"] += 1
            continue
        latencies.append((time.perf_counter() - started) * 1000)

        predicted: dict[str, dict[str, str]] = {}
        for detection in analysis.detections:
            predicted.setdefault(detection.category, detection.attributes)
        predicted_categories = set(predicted)

        for category in CATEGORIES:
            if category in expected_categories and category in predicted_categories:
                counts[category]["tp"] += 1
            elif category in predicted_categories:
                counts[category]["fp"] += 1
            elif category in expected_categories:
                counts[category]["fn"] += 1

        attribute_results = {}
        for category, wanted in expected.get("attributes", {}).items():
            for key, value in wanted.items():
                attribute_total += 1
                got = predicted.get(category, {}).get(key)
                hit = _matches(value, got)
                attribute_hits += hit
                attribute_results[f"{category}.{key}"] = {"expected": value, "predicted": got, "ok": hit}

        per_frame.append(
            {
                "frame_id": frame.frame_id,
                "caption": analysis.caption,
                "expected": sorted(expected_categories),
                "predicted": sorted(predicted_categories),
                "false_positives": sorted(predicted_categories - expected_categories),
                "misses": sorted(expected_categories - predicted_categories),
                "attributes": attribute_results,
                "latency_ms": round(latencies[-1], 1),
            }
        )

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 3) if denominator else None

    metrics = {}
    for category, c in counts.items():
        precision = ratio(c["tp"], c["tp"] + c["fp"])
        recall = ratio(c["tp"], c["tp"] + c["fn"])
        f1 = (
            round(2 * precision * recall / (precision + recall), 3)
            if precision and recall
            else None
        )
        metrics[category] = {**c, "precision": precision, "recall": recall, "f1": f1}

    ordered = sorted(latencies)
    return {
        "frames": len(items),
        "analysis_errors": len(errors),
        "category_metrics": metrics,
        "attribute_accuracy": ratio(attribute_hits, attribute_total),
        "attributes_checked": attribute_total,
        "latency_ms": {
            "mean": round(statistics.fmean(ordered), 1) if ordered else None,
            "p50": round(statistics.median(ordered), 1) if ordered else None,
            "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 1) if ordered else None,
        },
        "errors": errors,
        "per_frame": per_frame,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a frame analyzer against labels")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--analyzer", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--model", default="qwen3-vl:8b")
    parser.add_argument("--timeout", type=int, default=180, help="Per-frame model timeout (s)")
    parser.add_argument("--out", help="Write the full JSON report to this file")
    args = parser.parse_args(argv)

    labels_path = Path(args.labels)
    items = json.loads(labels_path.read_text(encoding="utf-8")).get("items")
    if not isinstance(items, list) or not items:
        parser.error("label file must contain a non-empty 'items' array")
    analyzer: FrameAnalyzer = (
        TextDescriptionAnalyzer()
        if args.analyzer == "mock"
        else OllamaVisionAnalyzer(model=args.model, timeout_seconds=args.timeout)
    )
    # Image paths in the label file are relative to the project root.
    report = evaluate(analyzer, items, labels_path.resolve().parent.parent)
    report = {"analyzer": args.analyzer, "model": args.model if args.analyzer == "ollama" else None, **report}

    summary = {k: v for k, v in report.items() if k not in ("per_frame",)}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full report written to {args.out}", file=sys.stderr)
    return 1 if report["analysis_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
