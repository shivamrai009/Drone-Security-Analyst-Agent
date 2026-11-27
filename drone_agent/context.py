from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Any

from .config import load_zone
from .storage import SQLiteIndex

_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


class SecurityAnalyst:
    """Grounded summaries and follow-up answers over the persisted index.

    Cross-frame context comes from the database, not from a model's memory:
    events sharing a track (or a single untracked event) in a zone form an
    incident, and alerts are linked to incidents through their evidence IDs.
    Every sentence produced here can be traced back to stored rows.
    """

    def __init__(self, index: SQLiteIndex, min_confidence: float = 0.5) -> None:
        self.index = index
        self.min_confidence = min_confidence
        self.zone_info = load_zone(index.property_timezone)

    # ----------------------------------------------------------------- context
    def incidents(self) -> list[dict[str, Any]]:
        alerts = self.index.query_alerts()
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for event in self.index.query_events():
            subject = event["track_id"] or event["event_id"]
            groups.setdefault((event["category"], subject, event["zone"]), []).append(event)

        incidents = []
        for (category, subject, zone), events in groups.items():
            event_ids = {event["event_id"] for event in events}
            linked = [a for a in alerts if event_ids.intersection(a["evidence_event_ids"])]
            first = datetime.fromisoformat(events[0]["observed_at"])
            last = datetime.fromisoformat(events[-1]["observed_at"])
            incidents.append(
                {
                    "category": category,
                    "subject": subject,
                    "zone": zone,
                    "first_seen": events[0]["observed_at"],
                    "last_seen": events[-1]["observed_at"],
                    "duration_seconds": int((last - first).total_seconds()),
                    "frames": [event["frame_id"] for event in events],
                    "attributes": events[-1]["attributes"],
                    "uncertain": any(
                        event["confidence"] is not None and event["confidence"] < self.min_confidence
                        for event in events
                    ),
                    "alerts": linked,
                }
            )
        return sorted(incidents, key=lambda item: item["first_seen"])

    def summarize(self) -> str:
        events = self.index.query_events()
        alerts = self.index.query_alerts()
        if not events:
            return "No object events have been indexed."
        counts = Counter(event["category"] for event in events)
        object_summary = ", ".join(f"{c}: {n}" for c, n in sorted(counts.items()))
        incidents = self.incidents()
        lines = [
            f"Indexed {len(events)} observations ({object_summary}) forming "
            f"{len(incidents)} incident(s); {len(alerts)} alert(s).",
            f"Timeline ({self.index.property_timezone}):",
        ]
        for incident in incidents:
            lines.append("  - " + self._describe_incident(incident))

        actionable = sorted(alerts, key=lambda a: (_SEVERITY_ORDER.get(a["severity"], 9), a["created_at"]))
        if actionable:
            lines.append("Recommended actions (highest severity first):")
            seen: set[tuple[str, str]] = set()
            for alert in actionable:
                key = (alert["rule_id"], alert["zone"])
                if key in seen or not alert.get("recommendation"):
                    continue
                seen.add(key)
                lines.append(
                    f"  - [{alert['severity']}] {alert['zone']}: {alert['recommendation']}"
                )
        else:
            lines.append("No rule fired; no action recommended.")
        return "\n".join(lines)

    def _describe_incident(self, incident: dict[str, Any]) -> str:
        start = self._local(incident["first_seen"])
        end = self._local(incident["last_seen"])
        span = f"{start:%Y-%m-%d %H:%M}"
        if end != start:
            span += f"-{end:%H:%M}" if end.date() == start.date() else f" to {end:%Y-%m-%d %H:%M}"
        detail = self._attribute_text(incident["attributes"])
        text = f"{span} {incident['zone']}: {incident['category']}{detail}, {len(incident['frames'])} frame(s)"
        if incident["uncertain"]:
            text += ", low-confidence (review)"
        if incident["alerts"]:
            text += " -> alerts: " + ", ".join(a["rule_id"] for a in incident["alerts"])
        return text

    # -------------------------------------------------------------- follow-ups
    def answer(self, question: str) -> str:
        normalized = question.lower()
        if any(word in normalized for word in ("recommend", "should i", "what to do", "action")):
            alerts = self.index.query_alerts()
            if not alerts:
                return "No alerts are indexed, so no action is recommended."
            ordered = sorted(
                alerts, key=lambda a: (_SEVERITY_ORDER.get(a["severity"], 9), a["created_at"])
            )
            return "Recommendations (highest severity first): " + " | ".join(
                f"[{a['severity']}] {a['zone']} ({a['rule_id']}): {a['recommendation']}"
                for a in ordered
            )
        if any(word in normalized for word in ("alert", "loiter", "after hours", "suspicious")):
            alerts = self.index.query_alerts()
            if not alerts:
                return "No alerts are indexed."
            return "Alerts: " + " | ".join(
                f"{alert['message']} [evidence: {', '.join(alert['evidence_event_ids'])}]"
                for alert in alerts
            )
        category = next(
            (
                canonical
                for canonical, pattern in (
                    ("truck", r"trucks?|pickups?"),
                    ("car", r"cars?"),
                    ("vehicle", r"vehicles?|vans?|suvs?"),
                    ("person", r"person|persons|people|intruders?|someone|anyone"),
                    ("animal", r"animals?|dogs?|cats?"),
                )
                if re.search(rf"\b({pattern})\b", normalized)
            ),
            None,
        )
        zone = next(
            (z for z in self.index.zones() if re.search(rf"\b{re.escape(z.lower())}\b", normalized)),
            None,
        )
        if category is None and zone is None and any(
            word in normalized for word in ("summary", "summarize", "summarise", "happened")
        ):
            return self.summarize()
        if category is None and zone is None and not any(
            word in normalized
            for word in ("object", "event", "observation", "video", "frame", "seen")
        ):
            return (
                "I can answer questions about indexed objects, zones, observations, "
                "alerts, and recommended actions; this question is outside that scope."
            )
        events = self.index.query_events(category=category, zone=zone)
        scope = " ".join(part for part in (category, f"at {zone}" if zone else None) if part)
        if not events:
            return f"No {scope or 'object'} events are indexed."
        descriptions = [
            f"{event['category']}{self._attribute_text(event['attributes'])} at {event['zone']} "
            f"({self._local(event['observed_at']):%Y-%m-%d %H:%M %Z}, frame {event['frame_id']})"
            for event in events
        ]
        return f"Found {len(events)} observation(s): " + "; ".join(descriptions)

    # ----------------------------------------------------------------- helpers
    def _local(self, timestamp: str) -> datetime:
        return datetime.fromisoformat(timestamp).astimezone(self.zone_info)

    @staticmethod
    def _attribute_text(attributes: dict[str, str]) -> str:
        parts = [
            attributes[key]
            for key in ("color", "make", "model", "type")
            if attributes.get(key) and not (key == "type" and attributes[key] == "vehicle")
        ]
        return f" ({' '.join(parts)})" if parts else ""
