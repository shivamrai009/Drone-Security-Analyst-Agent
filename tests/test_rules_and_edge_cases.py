"""Boundary and edge-case tests for rules, analyzer, storage, context and CLI."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from drone_agent.analyzer import TextDescriptionAnalyzer
from drone_agent.cli import main as cli_main
from drone_agent.config import PropertyConfig
from drone_agent.context import SecurityAnalyst
from drone_agent.models import Detection, Frame
from drone_agent.pipeline import DroneSecurityPipeline
from drone_agent.rules import AlertRules
from drone_agent.storage import SQLiteIndex


def frame(frame_id: str, observed_at: str, description: str, zone: str = "main gate",
          **extra: object) -> dict[str, object]:
    return {"frame_id": frame_id, "observed_at": observed_at, "zone": zone,
            "description": description, **extra}


class RuleTestCase(unittest.TestCase):
    config = PropertyConfig()

    def setUp(self) -> None:
        self.index = SQLiteIndex(":memory:")
        self.pipeline = DroneSecurityPipeline(
            TextDescriptionAnalyzer(), self.index, AlertRules(self.index, self.config)
        )

    def tearDown(self) -> None:
        self.index.close()

    def rule_ids(self) -> list[str]:
        return [alert["rule_id"] for alert in self.index.query_alerts()]


class AfterHoursTests(RuleTestCase):
    def test_quiet_hour_boundaries_are_start_inclusive_end_exclusive(self) -> None:
        cases = {
            "2025-03-09T21:59:59+05:30": False,
            "2025-03-09T22:00:00+05:30": True,
            "2025-03-10T05:59:59+05:30": True,
            "2025-03-10T06:00:00+05:30": False,
        }
        for number, (observed_at, expected) in enumerate(cases.items()):
            with self.subTest(observed_at=observed_at):
                result = self.pipeline.process(
                    frame(f"b-{number}", observed_at, "A person at the gate.")
                )
                self.assertEqual(bool(result["alerts"]), expected)

    def test_daytime_person_in_restricted_zone_does_not_alert(self) -> None:
        self.pipeline.process(frame("day", "2025-03-09T14:00:00+05:30", "A person at the gate."))
        self.assertEqual(self.rule_ids(), [])
        self.assertEqual(len(self.index.query_events(category="person")), 1)

    def test_person_in_unrestricted_zone_at_night_is_logged_without_alert(self) -> None:
        self.pipeline.process(
            frame("garage", "2025-03-09T23:00:00+05:30", "A person near the car.", zone="garage")
        )
        self.assertEqual(self.rule_ids(), [])

    def test_one_subject_across_midnight_alerts_once_per_quiet_window(self) -> None:
        tracks = {"person": "p-night"}
        self.pipeline.process(frame("n1", "2025-03-09T23:30:00+05:30", "A person.", track_ids=tracks))
        self.pipeline.process(frame("n2", "2025-03-10T00:30:00+05:30", "A person.", track_ids=tracks))
        self.assertEqual(self.rule_ids().count("after_hours_person"), 1)
        # A new quiet window the next night alerts again.
        self.pipeline.process(frame("n3", "2025-03-10T23:30:00+05:30", "A person.", track_ids=tracks))
        self.assertEqual(self.rule_ids().count("after_hours_person"), 2)

    def test_zone_matching_is_case_insensitive(self) -> None:
        self.pipeline.process(
            frame("case", "2025-03-09T23:00:00+05:30", "A person.", zone="Main Gate")
        )
        self.assertEqual(self.rule_ids(), ["after_hours_person"])

    def test_naive_timestamp_is_interpreted_in_property_timezone(self) -> None:
        # 23:00 local (IST) is 17:30 UTC; it must alert as local night time.
        self.pipeline.process(frame("naive", "2025-03-09T23:00:00", "A person."))
        self.assertEqual(self.rule_ids(), ["after_hours_person"])
        self.assertTrue(self.index.query_events()[0]["observed_at"].startswith("2025-03-09T17:30"))

    def test_low_confidence_detection_is_indexed_but_does_not_alert(self) -> None:
        self.pipeline.process(
            frame("hedge", "2025-03-09T23:00:00+05:30", "Possibly a person; view unclear.")
        )
        events = self.index.query_events()
        self.assertEqual(events[0]["confidence"], TextDescriptionAnalyzer.hedged_confidence)
        self.assertEqual(self.rule_ids(), [])


class ConfiguredCategoryTests(RuleTestCase):
    config = PropertyConfig(after_hours_categories=frozenset({"person", "vehicle"}))

    def test_vehicle_after_hours_alerts_only_when_configured(self) -> None:
        self.pipeline.process(
            frame("car", "2025-03-10T02:00:00+05:30", "A black car enters the main gate.")
        )
        self.assertEqual(self.rule_ids(), ["after_hours_vehicle"])

    def test_animal_after_hours_never_alerts_unless_configured(self) -> None:
        self.pipeline.process(frame("dog", "2025-03-10T02:00:00+05:30", "A dog at the gate."))
        self.assertEqual(self.rule_ids(), [])


class LoiteringTests(RuleTestCase):
    def process_track(self, times: list[str], track: str = "p-1", zone: str = "main gate") -> None:
        for number, observed_at in enumerate(times):
            self.pipeline.process(
                frame(f"{track}-{number}", observed_at, "A person remains here.",
                      zone=zone, track_ids={"person": track})
            )

    def test_exactly_at_threshold_alerts_once(self) -> None:
        self.process_track([
            "2025-03-09T12:00:00+05:30",
            "2025-03-09T12:05:00+05:30",
            "2025-03-09T12:06:00+05:30",
        ])
        self.assertEqual(self.rule_ids(), ["person_loitering"])
        alert = self.index.query_alerts()[0]
        self.assertEqual(alert["evidence_event_ids"], ["p-1-0:0", "p-1-1:0"])

    def test_gap_larger_than_max_gap_starts_a_new_session(self) -> None:
        # 5 minutes apart in total, but split by an 11-minute gap > 10-minute max gap.
        self.process_track([
            "2025-03-09T12:00:00+05:30",
            "2025-03-09T12:11:00+05:30",
            "2025-03-09T12:14:00+05:30",
        ])
        self.assertEqual(self.rule_ids(), [])

    def test_same_track_on_different_days_is_not_one_long_loiter(self) -> None:
        self.process_track(["2025-03-08T12:00:00+05:30", "2025-03-09T12:00:00+05:30"])
        self.assertEqual(self.rule_ids(), [])

    def test_loitering_only_evaluated_in_restricted_zones(self) -> None:
        self.process_track(
            ["2025-03-09T12:00:00+05:30", "2025-03-09T12:10:00+05:30"], zone="garage"
        )
        self.assertEqual(self.rule_ids(), [])

    def test_long_session_keeps_a_single_alert(self) -> None:
        # One frame every 5 minutes for 3 hours: far longer than the initial lookback.
        times = [f"2025-03-09T{12 + m // 60:02d}:{m % 60:02d}:00+05:30" for m in range(0, 180, 5)]
        self.process_track(times)
        self.assertEqual(self.rule_ids(), ["person_loitering"])


    def test_restart_mid_session_does_not_realert(self) -> None:
        self.process_track(["2025-03-09T12:00:00+05:30", "2025-03-09T12:05:00+05:30"])
        # New process: cold session cache, same database.
        restarted = DroneSecurityPipeline(
            TextDescriptionAnalyzer(), self.index, AlertRules(self.index, self.config)
        )
        restarted.process(frame("p-1-late", "2025-03-09T12:08:00+05:30", "A person remains here.",
                                track_ids={"person": "p-1"}))
        self.assertEqual(self.rule_ids(), ["person_loitering"])

    def test_out_of_order_frame_uses_database_session(self) -> None:
        self.process_track(["2025-03-09T12:00:00+05:30", "2025-03-09T12:06:00+05:30"])
        late = self.pipeline.process(frame("p-1-late", "2025-03-09T12:03:00+05:30",
                                           "A person remains here.", track_ids={"person": "p-1"}))
        self.assertFalse(late["duplicate"])
        self.assertEqual(len(late["events"]), 1)
        self.assertEqual(self.rule_ids(), ["person_loitering"])
        # A later in-order frame still belongs to the same session: no second alert.
        self.pipeline.process(frame("p-1-next", "2025-03-09T12:09:00+05:30",
                                    "A person remains here.", track_ids={"person": "p-1"}))
        self.assertEqual(self.rule_ids(), ["person_loitering"])


class RepeatEntryTests(RuleTestCase):
    def test_repeat_outside_window_does_not_alert(self) -> None:
        for frame_id, observed_at in (("v1", "2025-03-08T12:00:00+05:30"),
                                      ("v2", "2025-03-09T12:00:01+05:30")):
            self.pipeline.process(
                frame(frame_id, observed_at, "A blue pickup truck entered the garage.", zone="garage")
            )
        self.assertEqual(self.rule_ids(), [])

    def test_different_attributes_do_not_match(self) -> None:
        self.pipeline.process(frame("v1", "2025-03-08T12:00:00+05:30",
                                    "A blue pickup truck entered the garage.", zone="garage"))
        self.pipeline.process(frame("v2", "2025-03-08T12:10:00+05:30",
                                    "A red pickup truck entered the garage.", zone="garage"))
        self.assertEqual(self.rule_ids(), [])

    def test_third_entry_in_window_does_not_duplicate_notification(self) -> None:
        for minute in (0, 10, 20):
            self.pipeline.process(frame(f"v{minute}", f"2025-03-08T12:{minute:02d}:00+05:30",
                                        "A white van entered the garage.", zone="garage"))
        self.assertEqual(self.rule_ids(), ["repeated_vehicle_entry"])

    def test_presence_without_entry_is_not_counted(self) -> None:
        for minute in (0, 10):
            self.pipeline.process(frame(f"p{minute}", f"2025-03-08T12:{minute:02d}:00+05:30",
                                        "A white van is parked in the garage.", zone="garage"))
        self.assertEqual(self.rule_ids(), [])


class AnalyzerTests(unittest.TestCase):
    def categories(self, description: str) -> list[str]:
        analysis = TextDescriptionAnalyzer().analyze(
            Frame("f", "2025-03-09T12:00:00+05:30", "gate", description)
        )
        return [d.category for d in analysis.detections]

    def test_plurals_are_detected(self) -> None:
        self.assertEqual(self.categories("Two vehicles and three people near the fence."),
                         ["person", "vehicle"])

    def test_negated_mentions_are_not_detections(self) -> None:
        self.assertEqual(self.categories("No people or vehicles visible."), [])
        self.assertEqual(self.categories("No person visible."), [])

    def test_negation_does_not_leak_across_sentences(self) -> None:
        self.assertEqual(self.categories("No vehicles. A person stands at the gate."), ["person"])

    def test_vehicle_type_attributes(self) -> None:
        analysis = TextDescriptionAnalyzer().analyze(
            Frame("f", "2025-03-09T12:00:00+05:30", "gate", "A grey SUV drove into the lot.")
        )
        self.assertEqual(analysis.detections[0].attributes, {"type": "suv", "color": "gray"})
        self.assertEqual(analysis.detections[0].event_type, "entry")


class IngestionValidationTests(RuleTestCase):
    def test_missing_required_field_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required fields: zone"):
            self.pipeline.process({"frame_id": "x", "observed_at": "2025-03-09T12:00",
                                   "description": "A person."})

    def test_invalid_timestamp_is_rejected_before_analysis(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid ISO-8601"):
            self.pipeline.process(frame("bad", "yesterday", "A person."))
        self.assertEqual(self.index.query_frames(), [])

    def test_out_of_range_telemetry_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latitude"):
            self.pipeline.process(frame("lat", "2025-03-09T12:00", "A person.", latitude=123.0))
        with self.assertRaisesRegex(ValueError, "altitude"):
            self.pipeline.process(frame("alt", "2025-03-09T12:00", "A person.", altitude_m=-1))

    def test_duplicate_frame_skips_analysis(self) -> None:
        calls: list[str] = []

        class CountingAnalyzer(TextDescriptionAnalyzer):
            def analyze(self, value: Frame):  # type: ignore[override]
                calls.append(value.frame_id)
                return super().analyze(value)

        pipeline = DroneSecurityPipeline(CountingAnalyzer(), self.index, AlertRules(self.index))
        data = frame("dup", "2025-03-09T12:00:00+05:30", "A person.")
        pipeline.process(data)
        pipeline.process(data)
        self.assertEqual(calls, ["dup"])

    def test_unknown_config_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown config keys"):
            PropertyConfig.from_mapping({"loiter_secs": 10})


class StorageAndContextTests(RuleTestCase):
    def test_events_carry_telemetry_location(self) -> None:
        self.pipeline.process(frame("t", "2025-03-09T12:00:00+05:30", "A person.",
                                    latitude=18.52, longitude=73.85, altitude_m=20))
        event = self.index.query_events()[0]
        self.assertEqual((event["latitude"], event["longitude"], event["altitude_m"]),
                         (18.52, 73.85, 20.0))

    def test_attribute_term_search_is_parameterized(self) -> None:
        self.pipeline.process(frame("v", "2025-03-09T12:00:00+05:30", "A blue van.", zone="garage"))
        self.assertEqual(len(self.index.query_events(term="blue")), 1)
        self.assertEqual(self.index.query_events(term="' OR 1=1 --"), [])

    def test_file_database_persists_and_migrates_old_alert_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "old.sqlite")
            legacy = SQLiteIndex(path)
            legacy.connection.executescript(
                "DROP TABLE alerts; CREATE TABLE alerts (alert_id INTEGER PRIMARY KEY, "
                "rule_id TEXT, created_at TEXT, zone TEXT, severity TEXT, message TEXT, "
                "evidence_event_ids TEXT, dedupe_key TEXT UNIQUE);"
            )
            legacy.close()
            migrated = SQLiteIndex(path)
            migrated.add_frame(Frame("p", "2025-03-09T23:00:00+05:30", "main gate", "A person."),
                               [Detection("person")])
            AlertRules(migrated).evaluate(
                Frame("p", "2025-03-09T23:00:00+05:30", "main gate", "A person."),
                migrated.query_events(),
            )
            self.assertTrue(migrated.query_alerts()[0]["recommendation"])
            migrated.close()

    def test_summary_links_alerts_to_incidents_and_recommends_actions(self) -> None:
        tracks = {"person": "p-1"}
        self.pipeline.process(frame("a", "2025-03-09T00:01:00+05:30", "A person.", track_ids=tracks))
        self.pipeline.process(frame("b", "2025-03-09T00:06:00+05:30", "A person.", track_ids=tracks))
        summary = SecurityAnalyst(self.index).summarize()
        self.assertIn("1 incident(s)", summary)
        self.assertIn("00:01-00:06 main gate: person, 2 frame(s)", summary)
        self.assertIn("after_hours_person, person_loitering", summary)
        self.assertIn("[critical] main gate", summary)

    def test_follow_up_by_zone_and_recommendation(self) -> None:
        self.pipeline.process(frame("g", "2025-03-09T23:00:00+05:30", "A person."))
        self.pipeline.process(frame("c", "2025-03-09T12:00:00+05:30", "A red car.", zone="garage"))
        analyst = SecurityAnalyst(self.index)
        self.assertIn("Found 1 observation(s): vehicle (red car) at garage",
                      analyst.answer("What happened in the garage? show events"))
        self.assertIn("Recommendations (highest severity first): [critical]",
                      analyst.answer("What should I do?"))
        self.assertIn("No animal events", analyst.answer("Any animals?"))

    def test_empty_index_summary(self) -> None:
        self.assertEqual(SecurityAnalyst(self.index).summarize(),
                         "No object events have been indexed.")


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_demo_runs_with_structured_time_and_category_search(self) -> None:
        code, out, _ = self.run_cli("--category", "vehicle", "--since", "2025-03-09T00:00",
                                    "--until", "2025-03-10T23:59")
        self.assertEqual(code, 0)
        self.assertIn("RESULTS 2", out)
        self.assertIn("after_hours_vehicle", out)

    def test_bad_frame_is_reported_and_run_continues(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            scenario = Path(directory) / "s.json"
            scenario.write_text(
                '{"frames": [{"frame_id": "bad", "observed_at": "nope", "zone": "gate",'
                ' "description": "A person."}, {"frame_id": "ok", "observed_at":'
                ' "2025-03-09T12:00", "zone": "gate", "description": "A person."}]}',
                encoding="utf-8",
            )
            code, out, err = self.run_cli("--scenario", str(scenario))
        self.assertEqual(code, 1)
        self.assertIn("ANALYSIS_ERROR frame=bad", err)
        self.assertIn("FRAME ok", out)

    def test_quiet_mode_prints_only_query_results(self) -> None:
        code, out, _ = self.run_cli("--quiet", "--category", "truck")
        self.assertEqual(code, 0)
        self.assertNotIn("FRAME frame-001", out)
        self.assertNotIn("SUMMARY", out)
        self.assertIn("RESULTS 2", out)

    def test_benchmark_reports_latency(self) -> None:
        code, out, _ = self.run_cli("--benchmark-frames", "50")
        self.assertEqual(code, 0)
        self.assertIn("latency_ms_p95", out)




class EvaluationHarnessTests(unittest.TestCase):
    def test_metrics_count_hits_misses_false_positives_and_errors(self) -> None:
        from drone_agent.evaluate import evaluate

        items = [
            {"frame": {"frame_id": "a", "observed_at": "2025-03-10T09:00", "zone": "g",
                       "description": "A red car."},
             "expected": {"categories": ["vehicle"], "attributes": {"vehicle": {"color": "red"}}}},
            {"frame": {"frame_id": "b", "observed_at": "2025-03-10T09:01", "zone": "g",
                       "description": "A person and a dog."},
             "expected": {"categories": ["person"]}},
            {"frame": {"frame_id": "c", "observed_at": "2025-03-10T09:02", "zone": "g",
                       "description": "A rider on a scooter."},
             "expected": {"categories": ["person", "vehicle"]}},
        ]
        report = evaluate(TextDescriptionAnalyzer(), items, Path("."))
        metrics = report["category_metrics"]
        self.assertEqual((metrics["vehicle"]["tp"], metrics["vehicle"]["fn"]), (1, 1))
        self.assertEqual(metrics["animal"]["fp"], 1)
        self.assertEqual(report["attribute_accuracy"], 1.0)
        self.assertEqual(report["per_frame"][1]["false_positives"], ["animal"])

    def test_missing_image_is_an_error_not_an_empty_prediction(self) -> None:
        from drone_agent.analyzer import OllamaVisionAnalyzer
        from drone_agent.evaluate import evaluate

        items = [{"frame": {"frame_id": "x", "observed_at": "2025-03-10T09:00", "zone": "g",
                            "description": "A person.", "image_path": "missing.jpg"},
                  "expected": {"categories": ["person"]}}]
        report = evaluate(OllamaVisionAnalyzer(), items, Path(tempfile.gettempdir()))
        self.assertEqual(report["analysis_errors"], 1)
        self.assertEqual(report["category_metrics"]["person"]["fn"], 1)


if __name__ == "__main__":
    unittest.main()
