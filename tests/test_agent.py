from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from drone_agent.analyzer import (
    OllamaVisionAnalyzer,
    TextDescriptionAnalyzer,
    parse_vlm_output,
)
from drone_agent.config import PropertyConfig
from drone_agent.context import SecurityAnalyst
from drone_agent.models import Detection, Frame, FrameAnalysis
from drone_agent.pipeline import DroneSecurityPipeline
from drone_agent.rules import AlertRules
from drone_agent.storage import SQLiteIndex


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DroneAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = SQLiteIndex(":memory:")
        self.pipeline = DroneSecurityPipeline(
            TextDescriptionAnalyzer(), self.index, AlertRules(self.index)
        )

    def tearDown(self) -> None:
        self.index.close()

    def test_demo_scenario_indexes_events_and_expected_alerts(self) -> None:
        scenario = json.loads(
            (PROJECT_ROOT / "data" / "demo_scenario.json").read_text(encoding="utf-8")
        )
        config = PropertyConfig.from_file(PROJECT_ROOT / "data" / "property_config.json")
        self.pipeline = DroneSecurityPipeline(
            TextDescriptionAnalyzer(), self.index, AlertRules(self.index, config)
        )
        results = [self.pipeline.process(frame) for frame in scenario["frames"]]

        events = self.index.query_events()
        self.assertEqual(len(events), 9)
        self.assertEqual(len(self.index.query_frames()), 10)
        self.assertTrue(results[-1]["duplicate"])
        self.assertEqual(
            sorted(alert["rule_id"] for alert in self.index.query_alerts()),
            [
                "after_hours_person",
                "after_hours_vehicle",
                "person_loitering",
                "repeated_vehicle_entry",
            ],
        )
        self.assertTrue(all(alert["recommendation"] for alert in self.index.query_alerts()))
        self.assertEqual(
            [event["category"] for event in self.index.query_events(category="truck")],
            ["vehicle", "vehicle"],
        )
        self.assertEqual(
            self.index.query_events(zone="garage")[0]["attributes"],
            {"color": "blue", "make": "Ford", "model": "F-150", "type": "pickup truck"},
        )
        self.assertEqual(
            len(
                self.index.query_frames(
                    since="2025-03-08T12:30:00+05:30",
                    until="2025-03-08T13:00:00+05:30",
                )
            ),
            1,
        )
        garage_frame = self.index.query_frames(zone="garage")[0]
        self.assertEqual(garage_frame["altitude_m"], 22.0)
        self.assertEqual(garage_frame["latitude"], 18.5204)
        self.assertEqual(
            len(
                self.index.query_events(
                    since="2025-03-08T12:30:00+05:30",
                    until="2025-03-08T13:00:00+05:30",
                )
            ),
            1,
        )
        self.assertIn(
            "after_hours_person",
            {alert["rule_id"] for alert in self.index.query_alerts()},
        )
        self.assertIn(
            "person_loitering",
            {alert["rule_id"] for alert in self.index.query_alerts()},
        )
        self.assertIn(
            "repeated_vehicle_entry",
            {alert["rule_id"] for alert in self.index.query_alerts()},
        )
        self.assertEqual(len(results[-1]["alerts"]), 0)

    def test_duplicate_frame_is_idempotent(self) -> None:
        frame = {
            "frame_id": "duplicate",
            "observed_at": "2025-03-09T00:01:00+05:30",
            "zone": "main gate",
            "description": "A person is standing near the main gate.",
            "track_ids": {"person": "person-1"},
        }
        first = self.pipeline.process(frame)
        second = self.pipeline.process(frame)

        self.assertFalse(first["duplicate"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(len(self.index.query_events()), 1)
        self.assertEqual(len(self.index.query_alerts()), 1)

    def test_loitering_does_not_alert_below_duration_threshold(self) -> None:
        for frame_id, observed_at in (
            ("short-1", "2025-03-09T00:01:00+05:30"),
            ("short-2", "2025-03-09T00:04:59+05:30"),
        ):
            self.pipeline.process(
                {
                    "frame_id": frame_id,
                    "observed_at": observed_at,
                    "zone": "main gate",
                    "description": "A person remains near the main gate.",
                    "track_ids": {"person": "person-short-1"},
                }
            )

        self.assertNotIn(
            "person_loitering",
            {alert["rule_id"] for alert in self.index.query_alerts()},
        )
        self.assertEqual(
            {alert["rule_id"] for alert in self.index.query_alerts()},
            {"after_hours_person"},
        )

    def test_description_without_known_objects_produces_no_detection(self) -> None:
        frame = Frame(
            frame_id="empty",
            observed_at="2025-03-09T12:00:00+05:30",
            zone="perimeter",
            description="No objects visible.",
        )

        self.assertEqual(TextDescriptionAnalyzer().analyze(frame).detections, [])

    def test_generated_caption_is_persisted_with_the_frame(self) -> None:
        class FixedAnalyzer:
            def analyze(self, frame: Frame) -> FrameAnalysis:
                return FrameAnalysis(
                    caption=f"Generated caption for {frame.zone}.",
                    detections=[Detection(category="vehicle")],
                )

        pipeline = DroneSecurityPipeline(
            FixedAnalyzer(), self.index, AlertRules(self.index)
        )
        result = pipeline.process(
            {
                "frame_id": "caption-frame",
                "observed_at": "2025-03-09T12:00:00+05:30",
                "zone": "main gate",
                "description": "Unprocessed input text",
            }
        )

        self.assertEqual(
            result["caption"], "Generated caption for main gate."
        )
        self.assertEqual(
            self.index.query_frames()[0]["description"],
            "Generated caption for main gate.",
        )

    def test_malformed_vlm_output_is_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid JSON"):
            parse_vlm_output("not-json")

    def test_invalid_vlm_detection_is_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported VLM category"):
            parse_vlm_output(
                '{"caption":"A frame","detections":[{"category":["person"]}]}'
            )

    def test_vlm_caption_and_detections_are_both_parsed(self) -> None:
        analysis = parse_vlm_output(
            '{"caption":"A blue pickup is at the gate.",'
            '"detections":[{"category":"vehicle",'
            '"attributes":{"color":"blue","type":"pickup truck"},'
            '"confidence":0.83,"event_type":"presence"}]}'
        )

        self.assertEqual(analysis.caption, "A blue pickup is at the gate.")
        self.assertEqual(analysis.detections[0].category, "vehicle")

    def test_ollama_adapter_sends_image_and_returns_caption(self) -> None:
        class FakeResponse:
            def __enter__(self) -> FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                del args
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "response": json.dumps(
                            {
                                "caption": "A person is near the gate.",
                                "detections": [
                                    {
                                        "category": "person",
                                        "attributes": {},
                                        "confidence": 0.9,
                                        "event_type": "presence",
                                    }
                                ],
                            }
                        )
                    }
                ).encode("utf-8")

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "frame.png"
            image_path.write_bytes(b"test-image-bytes")
            frame = Frame(
                frame_id="vlm-frame",
                observed_at="2025-03-09T00:01:00+05:30",
                zone="main gate",
                description="Simulated context",
                image_path=str(image_path),
            )
            with patch("drone_agent.analyzer.urlopen", return_value=FakeResponse()) as request:
                analysis = OllamaVisionAnalyzer().analyze(frame)

        sent_payload = json.loads(request.call_args.args[0].data)
        self.assertTrue(sent_payload["images"])
        self.assertEqual(analysis.caption, "A person is near the gate.")
        self.assertEqual(analysis.detections[0].category, "person")

    def test_follow_up_answers_are_grounded_in_index(self) -> None:
        frame = {
            "frame_id": "person-frame",
            "observed_at": "2025-03-09T00:01:00+05:30",
            "zone": "main gate",
            "description": "A person is standing near the main gate.",
            "track_ids": {"person": "person-1"},
        }
        self.pipeline.process(frame)
        answer = SecurityAnalyst(self.index).answer("What objects were in the video?")

        self.assertIn("1 observation", answer)
        self.assertIn("person at main gate", answer)

    def test_context_does_not_answer_unrelated_questions_as_if_supported(self) -> None:
        answer = SecurityAnalyst(self.index).answer("What was the weather?")
        self.assertIn("outside that scope", answer)


if __name__ == "__main__":
    unittest.main()
