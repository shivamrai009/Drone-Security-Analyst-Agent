from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .models import Detection, Frame, parse_timestamp, utc_timestamp


class SQLiteIndex:
    def __init__(self, database_path: str, property_timezone: str = "Asia/Kolkata") -> None:
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self.property_timezone = property_timezone
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(database_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        if database_path != ":memory:":
            # WAL + NORMAL sync: durable across app crashes, far fewer fsyncs per
            # frame commit than the default rollback journal (see benchmark notes).
            self.connection.execute("PRAGMA journal_mode = WAL")
            self.connection.execute("PRAGMA synchronous = NORMAL")
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self.connection.executescript(
                """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id TEXT PRIMARY KEY,
                observed_at TEXT NOT NULL,
                zone TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                altitude_m REAL,
                description TEXT NOT NULL,
                image_path TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                frame_id TEXT NOT NULL REFERENCES frames(frame_id),
                observed_at TEXT NOT NULL,
                zone TEXT NOT NULL,
                category TEXT NOT NULL,
                attributes_json TEXT NOT NULL,
                confidence REAL,
                event_type TEXT NOT NULL,
                track_id TEXT
            );
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id INTEGER PRIMARY KEY,
                rule_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                zone TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                evidence_event_ids TEXT NOT NULL,
                dedupe_key TEXT NOT NULL UNIQUE,
                recommendation TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_events_time ON events(observed_at);
            CREATE INDEX IF NOT EXISTS idx_frames_time ON frames(observed_at);
            CREATE INDEX IF NOT EXISTS idx_events_category ON events(category);
            CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone);
            CREATE INDEX IF NOT EXISTS idx_events_track ON events(track_id, zone, observed_at);
            CREATE INDEX IF NOT EXISTS idx_events_entry
                ON events(category, event_type, zone, observed_at);
            CREATE INDEX IF NOT EXISTS idx_alerts_time ON alerts(created_at);
            """
            )
            # Lightweight migration for databases created before recommendations.
            columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(alerts)")}
            if "recommendation" not in columns:
                self.connection.execute(
                    "ALTER TABLE alerts ADD COLUMN recommendation TEXT NOT NULL DEFAULT ''"
                )
            self.connection.commit()

    def has_frame(self, frame_id: str) -> bool:
        with self._lock:
            row = self.connection.execute(
                "SELECT 1 FROM frames WHERE frame_id = ?", (frame_id,)
            ).fetchone()
        return row is not None

    def add_frame(self, frame: Frame, detections: list[Detection]) -> list[dict[str, Any]] | None:
        """Insert a frame once; return its events, or None when already indexed."""
        with self._lock:
            observed_at = utc_timestamp(
                parse_timestamp(frame.observed_at, self.property_timezone)
            )
            cursor = self.connection.execute(
                """
            INSERT OR IGNORE INTO frames
            (frame_id, observed_at, zone, latitude, longitude, altitude_m, description, image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    frame.frame_id,
                    observed_at,
                    frame.zone,
                    frame.latitude,
                    frame.longitude,
                    frame.altitude_m,
                    frame.description,
                    frame.image_path,
                ),
            )
            if cursor.rowcount == 0:
                return None

            events: list[dict[str, Any]] = []
            for index, detection in enumerate(detections):
                event_id = f"{frame.frame_id}:{index}"
                self.connection.execute(
                    """
                INSERT INTO events
                (event_id, frame_id, observed_at, zone, category, attributes_json,
                 confidence, event_type, track_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        event_id,
                        frame.frame_id,
                        observed_at,
                        frame.zone,
                        detection.category,
                        json.dumps(detection.attributes, sort_keys=True),
                        detection.confidence,
                        detection.event_type,
                        detection.track_id,
                    ),
                )
                events.append(self.get_event(event_id))
            self.connection.commit()
            return events

    def get_event(self, event_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.connection.execute(
                f"{self._EVENT_SELECT} WHERE events.event_id = ?", (event_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"No indexed event {event_id!r}")
            return self._event_dict(row)

    def query_events(
        self,
        *,
        category: str | None = None,
        zone: str | None = None,
        since: str | None = None,
        until: str | None = None,
        term: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[object] = []
        if category:
            canonical_category = "vehicle" if category.lower() in {"truck", "car"} else category.lower()
            conditions.append("events.category = ?")
            parameters.append(canonical_category)
            if category.lower() in {"truck", "car"}:
                conditions.append("lower(events.attributes_json) LIKE ?")
                parameters.append(f"%{category.lower()}%")
        if zone:
            conditions.append("lower(events.zone) = ?")
            parameters.append(zone.lower())
        if since:
            conditions.append("events.observed_at >= ?")
            parameters.append(
                utc_timestamp(parse_timestamp(since, self.property_timezone))
            )
        if until:
            conditions.append("events.observed_at <= ?")
            parameters.append(
                utc_timestamp(parse_timestamp(until, self.property_timezone))
            )
        if term:
            conditions.append(
                "(lower(events.attributes_json) LIKE ? OR lower(frames.description) LIKE ?)"
            )
            like_term = f"%{term.lower()}%"
            parameters.extend((like_term, like_term))

        sql = self._EVENT_SELECT
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY events.observed_at, events.event_id"
        with self._lock:
            rows = self.connection.execute(sql, parameters).fetchall()
        return [self._event_dict(row) for row in rows]

    def query_frames(
        self,
        *,
        zone: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[object] = []
        if zone:
            conditions.append("lower(zone) = ?")
            parameters.append(zone.lower())
        if since:
            conditions.append("observed_at >= ?")
            parameters.append(
                utc_timestamp(parse_timestamp(since, self.property_timezone))
            )
        if until:
            conditions.append("observed_at <= ?")
            parameters.append(
                utc_timestamp(parse_timestamp(until, self.property_timezone))
            )

        sql = "SELECT * FROM frames"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY observed_at, frame_id"
        with self._lock:
            rows = self.connection.execute(sql, parameters).fetchall()
        return [dict(row) for row in rows]

    def events_for_track(
        self,
        track_id: str,
        zone: str,
        category: str,
        *,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        """Observations for one track in one zone, optionally bounded in time.

        Bounding by time keeps loitering evaluation O(window) instead of
        O(track history) as a long-running track accumulates events.
        """
        sql = "SELECT * FROM events WHERE track_id = ? AND lower(zone) = ? AND category = ?"
        parameters: list[object] = [track_id, zone.lower(), category]
        if since:
            sql += " AND observed_at >= ?"
            parameters.append(since)
        if until:
            sql += " AND observed_at <= ?"
            parameters.append(until)
        sql += " ORDER BY observed_at, event_id"
        with self._lock:
            rows = self.connection.execute(sql, parameters).fetchall()
        return [self._event_dict(row) for row in rows]

    def matching_vehicle_entries(
        self, zone: str, attributes_json: str, since: str, until: str
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.connection.execute(
                """
            SELECT * FROM events
            WHERE category = 'vehicle' AND event_type = 'entry'
              AND lower(zone) = ? AND attributes_json = ?
              AND observed_at >= ? AND observed_at <= ?
            ORDER BY observed_at, event_id
            """,
                (zone.lower(), attributes_json, since, until),
            ).fetchall()
        return [self._event_dict(row) for row in rows]

    def save_alert(
        self,
        *,
        rule_id: str,
        created_at: str,
        zone: str,
        severity: str,
        message: str,
        evidence_event_ids: list[str],
        dedupe_key: str,
        recommendation: str = "",
    ) -> bool:
        with self._lock:
            cursor = self.connection.execute(
                """
            INSERT OR IGNORE INTO alerts
            (rule_id, created_at, zone, severity, message, evidence_event_ids,
             dedupe_key, recommendation)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    rule_id,
                    created_at,
                    zone,
                    severity,
                    message,
                    json.dumps(evidence_event_ids),
                    dedupe_key,
                    recommendation,
                ),
            )
            self.connection.commit()
        return cursor.rowcount == 1

    def query_alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT * FROM alerts ORDER BY created_at, alert_id"
            ).fetchall()
        return [
            {
                **dict(row),
                "evidence_event_ids": json.loads(row["evidence_event_ids"]),
            }
            for row in rows
        ]

    def zones(self) -> list[str]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT DISTINCT zone FROM frames ORDER BY zone"
            ).fetchall()
        return [row["zone"] for row in rows]

    _EVENT_SELECT = (
        "SELECT events.*, frames.description, frames.latitude, frames.longitude, "
        "frames.altitude_m FROM events JOIN frames USING(frame_id)"
    )

    @staticmethod
    def _event_dict(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["attributes"] = json.loads(result.pop("attributes_json"))
        return result

    def close(self) -> None:
        with self._lock:
            self.connection.close()
