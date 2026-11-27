from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Protocol
from urllib.request import Request, urlopen

from .models import Detection, Frame, FrameAnalysis


class FrameAnalyzer(Protocol):
    def analyze(self, frame: Frame) -> FrameAnalysis:
        ...


class TextDescriptionAnalyzer:
    """Deterministic analyzer for the simulated frame captions.

    It is a stand-in for a detector, not a language model: a small vocabulary,
    simple negation ("no person visible"), and hedging ("possibly a vehicle")
    are handled explicitly so the behaviour is predictable and testable.
    """

    _colors = ("blue", "black", "white", "red", "silver", "gray", "grey", "green", "yellow")
    _categories: tuple[tuple[str, str], ...] = (
        ("person", r"person|persons|people|man|men|woman|women|individuals?|intruders?|pedestrians?"),
        ("vehicle", r"trucks?|pickups?|cars?|vehicles?|vans?|suvs?|motorcycles?|ford|f-?150"),
        ("animal", r"dogs?|cats?|animals?|deer|cows?"),
    )
    _negations = {"no", "not", "without", "nobody", "none", "zero"}
    _hedges = r"\b(possibly|maybe|perhaps|might|appears? to|unclear|unidentified|likely|probably)\b"
    #: Heuristic confidence for hedged captions; keeps uncertainty explicit and
    #: below the default alert threshold. Plain captions keep confidence=None.
    hedged_confidence = 0.4

    def analyze(self, frame: Frame) -> FrameAnalysis:
        text = frame.description.lower()
        event_type = (
            "entry"
            if re.search(r"\b(entered|enters|entering|crossed|drove into|drives into|arrived at)\b", text)
            else "presence"
        )
        confidence = self.hedged_confidence if re.search(self._hedges, text) else None
        detections: list[Detection] = []
        for category, pattern in self._categories:
            if not self._mentions(text, pattern):
                continue
            attributes = self._vehicle_attributes(text) if category == "vehicle" else {}
            detections.append(
                Detection(
                    category=category,
                    attributes=attributes,
                    confidence=confidence,
                    event_type=event_type,
                    track_id=frame.track_ids.get(category),
                )
            )
        return FrameAnalysis(caption=frame.description, detections=detections)

    def _mentions(self, text: str, pattern: str) -> bool:
        """True when a category word appears without a preceding negation."""
        for match in re.finditer(rf"\b({pattern})\b", text):
            clause = re.split(r"[.;:!?,]|\bbut\b", text[: match.start()])[-1]
            preceding = re.findall(r"[a-z']+", clause)[-3:]
            if not self._negations.intersection(preceding):
                return True
        return False

    def _vehicle_attributes(self, text: str) -> dict[str, str]:
        attributes: dict[str, str] = {"type": "vehicle"}
        color = next((name for name in self._colors if re.search(rf"\b{name}\b", text)), None)
        if color:
            attributes["color"] = "gray" if color == "grey" else color
        if re.search(r"\bford\b", text):
            attributes["make"] = "Ford"
        if re.search(r"\bf-?150\b", text):
            attributes["model"] = "F-150"
        for pattern, vehicle_type in (
            (r"pickups?|trucks?", "pickup truck"),
            (r"vans?", "van"),
            (r"suvs?", "suv"),
            (r"motorcycles?", "motorcycle"),
            (r"cars?", "car"),
        ):
            if re.search(rf"\b({pattern})\b", text):
                attributes["type"] = vehicle_type
                break
        return attributes


class OllamaVisionAnalyzer:
    """Optional local VLM adapter using Ollama's HTTP generate endpoint."""

    def __init__(
        self,
        model: str = "qwen3-vl:8b",
        endpoint: str = "http://localhost:11434/api/generate",
        timeout_seconds: int = 90,
    ) -> None:
        self.model = model
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def analyze(self, frame: Frame) -> FrameAnalysis:
        if not frame.image_path:
            raise ValueError(
                f"Frame {frame.frame_id!r} has no image_path; the VLM needs an image"
            )

        image = Path(frame.image_path).read_bytes()
        prompt = (
            "Inspect this security-camera frame. Return only JSON with this shape: "
            '{"caption":"concise visible-scene description",'
            '"detections":[{"category":"person|vehicle|animal|unknown",'
            '"attributes":{"color":"...","type":"..."},'
            '"confidence":0.0,"event_type":"presence|entry"}]}. '
            "Do not identify a person. Use only visible evidence. "
            f"Context: time={frame.observed_at}; zone={frame.zone}; "
            f"telemetry description={frame.description!r}."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "images": [base64.b64encode(image).decode("ascii")],
                "format": "json",
                "stream": False,
            }
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("Ollama response must be a JSON object")
        raw_output = result.get("response")
        if not isinstance(raw_output, str):
            raise ValueError("Ollama response did not contain text in 'response'")
        return parse_vlm_output(raw_output, frame.track_ids)


def parse_vlm_output(
    raw_output: str, track_ids: dict[str, str] | None = None
) -> FrameAnalysis:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ValueError("VLM output was not valid JSON") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("detections"), list):
        raise ValueError("VLM output must contain a detections array")
    caption = parsed.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("VLM output must contain a non-empty caption")

    allowed_categories = {"person", "vehicle", "animal", "unknown"}
    allowed_event_types = {"presence", "entry"}
    detections: list[Detection] = []
    for item in parsed["detections"]:
        if not isinstance(item, dict):
            raise ValueError("Each VLM detection must be an object")
        category = item.get("category")
        attributes = item.get("attributes", {})
        confidence = item.get("confidence")
        event_type = item.get("event_type", "presence")
        if not isinstance(category, str) or category not in allowed_categories:
            raise ValueError(f"Unsupported VLM category: {category!r}")
        if not isinstance(attributes, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in attributes.items()
        ):
            raise ValueError("VLM attributes must be string-to-string values")
        if confidence is not None and (
            not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1
        ):
            raise ValueError("VLM confidence must be between 0 and 1")
        if not isinstance(event_type, str) or event_type not in allowed_event_types:
            raise ValueError(f"Unsupported VLM event_type: {event_type!r}")
        detections.append(
            Detection(
                category=category,
                attributes=attributes,
                confidence=float(confidence) if confidence is not None else None,
                event_type=event_type,
                track_id=(track_ids or {}).get(category),
            )
        )
    return FrameAnalysis(caption=caption.strip(), detections=detections)
