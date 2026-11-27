from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import load_zone


def parse_timestamp(value: str, property_timezone: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc

    zone = load_zone(property_timezone)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=zone)
    return parsed


def utc_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class Frame:
    frame_id: str
    observed_at: str
    zone: str
    description: str
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    image_path: str | None = None
    track_ids: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: dict[str, object]) -> Frame:
        required = ("frame_id", "observed_at", "zone", "description")
        missing = [key for key in required if not value.get(key)]
        if missing:
            raise ValueError(f"Frame is missing required fields: {', '.join(missing)}")

        track_ids_value = value.get("track_ids", {})
        if not isinstance(track_ids_value, dict) or not all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in track_ids_value.items()
        ):
            raise ValueError("track_ids must be an object containing string values")

        def optional_float(key: str) -> float | None:
            item = value.get(key)
            if item is None:
                return None
            try:
                return float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a number") from exc

        latitude = optional_float("latitude")
        longitude = optional_float("longitude")
        altitude_m = optional_float("altitude_m")
        if latitude is not None and not -90 <= latitude <= 90:
            raise ValueError("latitude must be between -90 and 90")
        if longitude is not None and not -180 <= longitude <= 180:
            raise ValueError("longitude must be between -180 and 180")
        if altitude_m is not None and altitude_m < 0:
            raise ValueError("altitude_m must not be negative")
        # Validate the timestamp at ingestion so bad input fails before analysis.
        parse_timestamp(str(value["observed_at"]), "UTC")

        return cls(
            frame_id=str(value["frame_id"]),
            observed_at=str(value["observed_at"]),
            zone=str(value["zone"]),
            description=str(value["description"]),
            latitude=latitude,
            longitude=longitude,
            altitude_m=altitude_m,
            image_path=str(value["image_path"]) if value.get("image_path") else None,
            track_ids=dict(track_ids_value),
        )


@dataclass(frozen=True)
class Detection:
    category: str
    attributes: dict[str, str] = field(default_factory=dict)
    confidence: float | None = None
    event_type: str = "presence"
    track_id: str | None = None


@dataclass(frozen=True)
class FrameAnalysis:
    caption: str
    detections: list[Detection]
