from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from .analyzer import FrameAnalyzer
from .models import Frame
from .rules import AlertRules
from .storage import SQLiteIndex


class DroneSecurityPipeline:
    """validate -> (skip if already indexed) -> analyze -> index -> rules."""

    def __init__(
        self,
        analyzer: FrameAnalyzer,
        index: SQLiteIndex,
        rules: AlertRules,
    ) -> None:
        self.analyzer = analyzer
        self.index = index
        self.rules = rules

    def process(self, frame_data: dict[str, object]) -> dict[str, Any]:
        started = time.perf_counter()
        frame = Frame.from_mapping(frame_data)
        # Check before analysis so re-delivered frames never pay for (VLM) inference.
        if self.index.has_frame(frame.frame_id):
            return self._result(frame.frame_id, None, True, [], [], started)
        analysis = self.analyzer.analyze(frame)
        indexed_frame = replace(frame, description=analysis.caption)
        events = self.index.add_frame(indexed_frame, analysis.detections)
        if events is None:  # lost a race with a concurrent writer
            return self._result(frame.frame_id, analysis.caption, True, [], [], started)
        alerts = self.rules.evaluate(indexed_frame, events)
        return self._result(frame.frame_id, analysis.caption, False, events, alerts, started)

    @staticmethod
    def _result(
        frame_id: str,
        caption: str | None,
        duplicate: bool,
        events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        started: float,
    ) -> dict[str, Any]:
        return {
            "frame_id": frame_id,
            "caption": caption,
            "duplicate": duplicate,
            "events": events,
            "alerts": alerts,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }
