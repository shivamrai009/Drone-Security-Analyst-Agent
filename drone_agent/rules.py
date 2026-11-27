from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

from .config import PropertyConfig, load_zone
from .models import Frame, parse_timestamp, utc_timestamp
from .storage import SQLiteIndex

#: Deterministic, rule-specific next steps. Recommendations are advisory text
#: attached to an alert; they never trigger actions (no flight commands).
RECOMMENDATIONS = {
    "after_hours_person": (
        "Review the evidence frames and verify on site or by intercom before acting. "
        "Do not attempt to identify the person from footage alone."
    ),
    "after_hours_vehicle": (
        "Check whether an after-hours delivery or resident arrival was expected; "
        "if not, review the evidence frames and notify on-site security."
    ),
    "person_loitering": (
        "Schedule a drone re-check of this zone and consider dispatching on-site "
        "security; escalate if the person is still present."
    ),
    "repeated_vehicle_entry": (
        "Confirm with the owner whether repeated entries are expected (resident, "
        "staff, delivery). Attributes are similar, not a confirmed identity."
    ),
}


@dataclass
class _Session:
    """In-memory loitering session for one track in one zone."""

    start: datetime
    last_seen: datetime
    frames: int
    alerted: bool = False


class AlertRules:
    """Explicit, configurable alert policy evaluated on structured events only."""

    def __init__(
        self,
        index: SQLiteIndex,
        config: PropertyConfig | None = None,
        **overrides: Any,
    ) -> None:
        base = config or PropertyConfig()
        if overrides:
            values = {**base.__dict__, **overrides}
            if "property_timezone" in values:
                values["timezone"] = values.pop("property_timezone")
            base = PropertyConfig.from_mapping(values)
        self.index = index
        self.config = base
        self.zone_info = load_zone(base.timezone)
        self.quiet_start = time.fromisoformat(base.quiet_start)
        self.quiet_end = time.fromisoformat(base.quiet_end)
        self.loiter_max_gap = timedelta(seconds=base.loiter_max_gap_seconds)
        self.repeat_window = timedelta(minutes=base.repeat_window_minutes)
        self._sessions: dict[tuple[str, str], _Session] = {}

    def evaluate(self, frame: Frame, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        local_time = parse_timestamp(frame.observed_at, self.config.timezone).astimezone(
            self.zone_info
        )
        for event in events:
            if not self._confident_enough(event):
                # Uncertain detections stay searchable but never raise alerts.
                continue
            zone_key = str(event["zone"]).lower()
            restricted = zone_key in self.config.restricted_zones
            category = event["category"]

            if (
                restricted
                and category in self.config.after_hours_categories
                and self._is_quiet_hour(local_time.time())
            ):
                self._evaluate_after_hours(event, local_time, created)

            if restricted and category == "person" and event["track_id"]:
                self._evaluate_loitering(event, local_time, created)

            if category == "vehicle" and event["event_type"] == "entry":
                self._evaluate_repeat_entry(event, local_time, created)
        return created

    def _confident_enough(self, event: dict[str, Any]) -> bool:
        confidence = event.get("confidence")
        return confidence is None or confidence >= self.config.min_alert_confidence

    def _is_quiet_hour(self, current: time) -> bool:
        if self.quiet_start <= self.quiet_end:
            return self.quiet_start <= current < self.quiet_end
        return current >= self.quiet_start or current < self.quiet_end

    def _quiet_window_date(self, local_time: datetime) -> date:
        """Date on which the current quiet window started.

        A 22:00-06:00 window crosses midnight; keying de-duplication on the
        calendar date would alert twice for one subject seen at 23:30 and 00:30.
        """
        crosses_midnight = self.quiet_start > self.quiet_end
        if crosses_midnight and local_time.time() < self.quiet_end:
            return local_time.date() - timedelta(days=1)
        return local_time.date()

    def _evaluate_after_hours(
        self, event: dict[str, Any], local_time: datetime, created: list[dict[str, Any]]
    ) -> None:
        category = event["category"]
        rule_id = f"after_hours_{category}"
        subject = event["track_id"] or event["event_id"]
        zone_key = event["zone"].lower()
        self._create_alert(
            created,
            rule_id=rule_id,
            created_at=utc_timestamp(local_time),
            zone=event["zone"],
            severity="critical" if category == "person" else "warning",
            message=(
                f"{category.capitalize()} observed after hours at {event['zone']} "
                f"({local_time:%H:%M}, quiet hours {self.config.quiet_start}-"
                f"{self.config.quiet_end})."
            ),
            evidence=[event["event_id"]],
            dedupe_key=f"{rule_id}:{subject}:{zone_key}:{self._quiet_window_date(local_time)}",
        )

    def _evaluate_loitering(
        self, event: dict[str, Any], local_time: datetime, created: list[dict[str, Any]]
    ) -> None:
        current = datetime.fromisoformat(event["observed_at"])
        state = self._session_state(event, current)
        duration = (current - state.start).total_seconds()
        if state.frames < 2 or duration < self.config.loiter_seconds or state.alerted:
            return
        # Fetch evidence once, when the threshold is first crossed.
        session = self.index.events_for_track(
            event["track_id"], event["zone"], "person",
            since=utc_timestamp(state.start), until=event["observed_at"],
        )
        state.alerted = True
        self._create_alert(
            created,
            rule_id="person_loitering",
            created_at=utc_timestamp(local_time),
            zone=event["zone"],
            severity="warning",
            message=(
                f"Person remained near {event['zone']} for {int(duration // 60)} min "
                f"{int(duration % 60)} s across {len(session)} frames "
                f"(threshold {self.config.loiter_seconds} s)."
            ),
            evidence=[item["event_id"] for item in session],
            dedupe_key=(
                f"loitering:{event['track_id']}:{event['zone'].lower()}:"
                f"{utc_timestamp(state.start)}"
            ),
        )

    def _session_state(self, event: dict[str, Any], current: datetime) -> _Session:
        """O(1) per frame for in-order frames; DB search only on cache miss.

        The cache holds (start, last_seen, frame count) per track and zone. An
        in-order frame within the max gap extends the session; one beyond it
        starts a new session. A cold start (new process) or an out-of-order
        frame falls back to the bounded database search below, so results
        never depend on the cache being warm.
        """
        key = (event["track_id"], event["zone"].lower())
        state = self._sessions.get(key)
        if state is not None and current >= state.last_seen:
            if current - state.last_seen <= self.loiter_max_gap:
                state.last_seen = current
                state.frames += 1
            else:
                state = _Session(start=current, last_seen=current, frames=1)
                self._sessions[key] = state
            return state
        session = self._track_session(event, current)
        start = datetime.fromisoformat(session[0]["observed_at"]) if session else current
        state = _Session(start=start, last_seen=current, frames=max(len(session), 1))
        self._sessions[key] = state
        return state

    def _track_session(self, event: dict[str, Any], current: datetime) -> list[dict[str, Any]]:
        """Find the continuous session ending at this event with a bounded query.

        Used on cache misses. Start with a small lookback and widen it only
        while the session reaches the window edge, so a long session keeps a
        stable start (and therefore a stable dedupe key).
        """
        lookback = timedelta(seconds=self.config.loiter_seconds) * 2 + self.loiter_max_gap
        while True:
            since = current - lookback
            observations = self.index.events_for_track(
                event["track_id"],
                event["zone"],
                "person",
                since=utc_timestamp(since),
                until=event["observed_at"],
            )
            session = self._continuous_session(observations)
            if not session or session[0] is not observations[0]:
                return session
            if datetime.fromisoformat(session[0]["observed_at"]) - since > self.loiter_max_gap:
                return session
            if lookback > timedelta(days=7):
                return session
            lookback *= 2

    def _continuous_session(self, observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Trailing observations with no gap larger than loiter_max_gap."""
        if not observations:
            return []
        session = [observations[-1]]
        for item in reversed(observations[:-1]):
            gap = datetime.fromisoformat(session[0]["observed_at"]) - datetime.fromisoformat(
                item["observed_at"]
            )
            if gap > self.loiter_max_gap:
                break
            session.insert(0, item)
        return session

    def _evaluate_repeat_entry(
        self, event: dict[str, Any], local_time: datetime, created: list[dict[str, Any]]
    ) -> None:
        fingerprint = json.dumps(event["attributes"], sort_keys=True)
        current = datetime.fromisoformat(event["observed_at"])
        matches = self.index.matching_vehicle_entries(
            event["zone"],
            fingerprint,
            utc_timestamp(current - self.repeat_window),
            event["observed_at"],
        )
        if len(matches) < 2:
            return
        details = " ".join(
            value
            for value in (
                event["attributes"].get("color"),
                event["attributes"].get("model") or event["attributes"].get("type"),
            )
            if value
        ) or "vehicle"
        self._create_alert(
            created,
            rule_id="repeated_vehicle_entry",
            created_at=utc_timestamp(local_time),
            zone=event["zone"],
            severity="info",
            message=(
                f"Similar {details} entry observed {len(matches)} times at "
                f"{event['zone']} within {self.config.repeat_window_minutes} min "
                "(review notification, not an identity match)."
            ),
            evidence=[item["event_id"] for item in matches],
            dedupe_key=(
                f"repeat-entry:{event['zone'].lower()}:{fingerprint}:"
                f"{matches[0]['observed_at']}"
            ),
        )

    def _create_alert(
        self,
        created: list[dict[str, Any]],
        *,
        rule_id: str,
        created_at: str,
        zone: str,
        severity: str,
        message: str,
        evidence: list[str],
        dedupe_key: str,
    ) -> None:
        recommendation = RECOMMENDATIONS.get(rule_id, "Review the evidence frames.")
        if self.index.save_alert(
            rule_id=rule_id,
            created_at=created_at,
            zone=zone,
            severity=severity,
            message=message,
            evidence_event_ids=evidence,
            dedupe_key=dedupe_key,
            recommendation=recommendation,
        ):
            created.append(
                {
                    "rule_id": rule_id,
                    "created_at": created_at,
                    "zone": zone,
                    "severity": severity,
                    "message": message,
                    "evidence_event_ids": evidence,
                    "recommendation": recommendation,
                }
            )
