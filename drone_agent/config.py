from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from datetime import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def load_zone(name: str) -> ZoneInfo:
    """Return an IANA zone with an actionable error when tz data is missing."""
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown time zone {name!r}. On Windows, install the IANA database "
            "with 'python -m pip install -r requirements.txt' (tzdata)."
        ) from exc


@dataclass(frozen=True)
class PropertyConfig:
    """All policy knobs for one property, kept in one place for boundary tests."""

    timezone: str = "Asia/Kolkata"
    quiet_start: str = "22:00"
    quiet_end: str = "06:00"
    restricted_zones: frozenset[str] = field(
        default_factory=lambda: frozenset({"main gate"})
    )
    after_hours_categories: frozenset[str] = field(
        default_factory=lambda: frozenset({"person"})
    )
    loiter_seconds: int = 300
    loiter_max_gap_seconds: int = 600
    repeat_window_minutes: int = 1440
    min_alert_confidence: float = 0.5

    def __post_init__(self) -> None:
        load_zone(self.timezone)
        time.fromisoformat(self.quiet_start)
        time.fromisoformat(self.quiet_end)
        object.__setattr__(
            self, "restricted_zones", frozenset(z.lower() for z in self.restricted_zones)
        )
        object.__setattr__(
            self,
            "after_hours_categories",
            frozenset(c.lower() for c in self.after_hours_categories),
        )
        if self.loiter_seconds <= 0 or self.loiter_max_gap_seconds <= 0:
            raise ValueError("Loitering thresholds must be positive")
        if self.repeat_window_minutes <= 0:
            raise ValueError("repeat_window_minutes must be positive")
        if not 0 <= self.min_alert_confidence <= 1:
            raise ValueError("min_alert_confidence must be between 0 and 1")

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> PropertyConfig:
        known = {item.name for item in fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {', '.join(sorted(unknown))}")
        data = dict(value)
        for key in ("restricted_zones", "after_hours_categories"):
            if key in data:
                data[key] = frozenset(data[key])
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path) -> PropertyConfig:
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))
