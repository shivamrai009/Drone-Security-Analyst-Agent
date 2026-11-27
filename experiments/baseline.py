"""The initial (pre-review) analyzer and rule logic, preserved verbatim in
behaviour so experiments can measure the reviewed implementation against it.

Only adapted where the storage API changed signature; the decision logic is the
original: calendar-date de-duplication, loitering over the full track history
in every zone, no confidence gate, substring-free but plural-blind regexes.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from drone_agent.models import Detection, Frame, FrameAnalysis, parse_timestamp, utc_timestamp
from drone_agent.storage import SQLiteIndex


class BaselineTextAnalyzer:
    _colors = ("blue", "black", "white", "red", "silver", "gray", "grey")

    def analyze(self, frame: Frame) -> FrameAnalysis:
        text = frame.description.lower()
        event_type = (
            "entry"
            if re.search(r"\b(entered|enters|crossed|drove into|arrived at)\b", text)
            else "presence"
        )
        detections: list[Detection] = []
        if re.search(r"\b(person|people|man|woman|individual)\b", text):
            detections.append(Detection("person", event_type=event_type,
                                        track_id=frame.track_ids.get("person")))
        if re.search(r"\b(truck|pickup|car|vehicle|van|ford|f-?150)\b", text):
            attributes: dict[str, str] = {"type": "vehicle"}
            color = next((c for c in self._colors if re.search(rf"\b{c}\b", text)), None)
            if color:
                attributes["color"] = "gray" if color == "grey" else color
            if re.search(r"\b(pickup|truck)\b", text):
                attributes["type"] = "pickup truck"
            detections.append(Detection("vehicle", attributes=attributes, event_type=event_type,
                                        track_id=frame.track_ids.get("vehicle")))
        if re.search(r"\b(dog|cat|animal)\b", text):
            detections.append(Detection("animal", event_type=event_type,
                                        track_id=frame.track_ids.get("animal")))
        return FrameAnalysis(caption=frame.description, detections=detections)


class BaselineAlertRules:
    def __init__(self, index: SQLiteIndex, *, property_timezone: str = "Asia/Kolkata",
                 quiet_start: str = "22:00", quiet_end: str = "06:00",
                 restricted_zones: set[str] | None = None, loiter_seconds: int = 300,
                 repeat_window_minutes: int = 1440) -> None:
        self.index = index
        self.property_timezone = property_timezone
        self.quiet_start = time.fromisoformat(quiet_start)
        self.quiet_end = time.fromisoformat(quiet_end)
        self.restricted_zones = {z.lower() for z in (restricted_zones or {"main gate"})}
        self.loiter_seconds = loiter_seconds
        self.repeat_window = timedelta(minutes=repeat_window_minutes)

    def evaluate(self, frame: Frame, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        local_time = parse_timestamp(frame.observed_at, self.property_timezone).astimezone(
            ZoneInfo(self.property_timezone))
        for event in events:
            zone_key = str(event["zone"]).lower()
            if (event["category"] == "person" and zone_key in self.restricted_zones
                    and self._is_quiet_hour(local_time.time())):
                subject = event["track_id"] or event["event_id"]
                self._alert(created, "after_hours_person", local_time, event["zone"],
                            [event["event_id"]],
                            f"after-hours:{subject}:{zone_key}:{local_time.date()}")
            if event["category"] == "person" and event["track_id"]:
                observations = self.index.events_for_track(event["track_id"], event["zone"], "person")
                if len(observations) >= 2:
                    first = datetime.fromisoformat(observations[0]["observed_at"])
                    last = datetime.fromisoformat(observations[-1]["observed_at"])
                    if (last - first).total_seconds() >= self.loiter_seconds:
                        self._alert(created, "person_loitering", local_time, event["zone"],
                                    [o["event_id"] for o in observations],
                                    f"loitering:{event['track_id']}:{zone_key}:{local_time.date()}")
            if event["category"] == "vehicle" and event["event_type"] == "entry":
                fingerprint = json.dumps(event["attributes"], sort_keys=True)
                matches = self.index.matching_vehicle_entries(
                    event["zone"], fingerprint, utc_timestamp(local_time - self.repeat_window),
                    "9999-12-31")
                if len(matches) >= 2:
                    self._alert(created, "repeated_vehicle_entry", local_time, event["zone"],
                                [m["event_id"] for m in matches],
                                f"repeat-entry:{zone_key}:{fingerprint}:{local_time.date()}")
        return created

    def _is_quiet_hour(self, current: time) -> bool:
        if self.quiet_start <= self.quiet_end:
            return self.quiet_start <= current < self.quiet_end
        return current >= self.quiet_start or current < self.quiet_end

    def _alert(self, created, rule_id, local_time, zone, evidence, dedupe_key) -> None:
        if self.index.save_alert(rule_id=rule_id, created_at=utc_timestamp(local_time), zone=zone,
                                 severity="warning", message=rule_id,
                                 evidence_event_ids=evidence, dedupe_key=dedupe_key):
            created.append({"rule_id": rule_id})
