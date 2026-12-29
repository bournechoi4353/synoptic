import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from synoptic import gap_detector as detector, models
from synoptic.contract import point


MATCH = dict(match_key="test", field_m=[16, 8], alliances={"red": [1, 2, 3], "blue": [4, 5, 6]},
             video=dict(fps=60, frame_count=12000), clock=dict(start_frame=0, auto_end_frame=1200,
             teleop_frame=1440, auto_s=20, teleop_s=140))
ENDS = {"corner_right": True, "corner_left": False}


def sample(frame, x=4, team=1):
    return point(MATCH, frame, str(team), team, "red", x, 3, "observed", ("main",), .8, .9)


def call(frame, x=4, color="red"):
    return dict(frame=frame, camera="corner_right", teams=[1], detections=[[color, x, 3, .99]])


class GapTests(unittest.TestCase):
    def test_side_and_team_selection_from_direct_and_estimated_positions(self):
        rows = [sample(0), sample(0, 6, 2), sample(0, 13, 3), sample(12, 6, 2),
                replace(sample(6, 8), source="interpolated", cameras=())]
        gaps = detector.targets(MATCH, rows, [0, 6, 12])
        # Team 2 has only a 0.2 s gap. Team 1 crosses the midline at frame 6.
        self.assertEqual(detector.plan(gaps, ENDS, 16), {
            (6, "corner_left"): [1, 3], (6, "corner_right"): [1],
            (12, "corner_left"): [3], (12, "corner_right"): [1]})
        self.assertFalse(detector.plan(gaps, {}, 16))

    def test_schedule_skips_pause_weak_identity_expired_and_full_alliance(self):
        rows = [sample(0), sample(1194), replace(sample(6, 6, 2), identity_confidence=.5)]
        self.assertFalse(detector.targets(MATCH, rows, [600, 1200, 1440]))
        self.assertFalse(detector.targets(MATCH, rows[2:], [12]))
        rows = [sample(0), sample(6, 6, 2), sample(6, 10, 3), sample(6, 12, None)]
        self.assertFalse(detector.targets(MATCH, rows, [6]))

    def test_association_declines_nearby_teammates_wrong_color_and_competing_boxes(self):
        main = [sample(0), sample(6, 5.5, 2)]
        gaps = detector.targets(MATCH, main, [6])
        for c in [call(6, 4.75), call(6, 4, "blue"), call(6, 7),
                  dict(call(6), detections=[["red", 3, 3, .95], ["red", 5, 3, .92]])]:
            self.assertFalse(list(detector.associate(main[:1] if len(c["detections"]) > 1 else main,
                                                     gaps, [c])))
        targets = gaps[6] + [replace(gaps[6][0], team=3, x_m=4.15)]
        self.assertFalse(list(detector.associate(main, {6: targets}, [dict(call(6), teams=[1, 3])])))

    def test_no_gaps_skips_parallax_and_merge_rejects_off_schedule_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            video = out / "input.mp4"
            video.write_bytes(b"test")
            (out / "result.json").write_text("{}")
            (out / "tracks.parquet").write_bytes(b"tracks")
            result = dict(sha256=models.sha256(video), fps=60)
            request = dict(path=str(video), sha256=result["sha256"])
            main = [sample(0)]
            with patch.object(detector, "load_main", return_value=(result, MATCH, main)), \
                    patch.object(detector, "prepare", return_value=([0], {})):
                detector.run(out / "missing", request, out)
                merged, info = detector.integrate(out, MATCH, main, result)
                self.assertEqual(merged, main)
                self.assertEqual((info["calls"], info["fills"]), (0, 0))
            path = out / "gap_detections.json"
            doc = json.loads(path.read_text())
            doc.update(ends=ENDS, calls=[call(6), call(12)])
            gaps = detector.targets(MATCH, main, [0, 6, 12])
            with patch.object(detector, "prepare", return_value=([0, 6, 12], gaps)):
                path.write_text(json.dumps(doc))
                merged, info = detector.integrate(out, MATCH, main, result)
                self.assertEqual(info["fills"], 2)
                self.assertEqual(merged[1].identity_confidence, main[0].identity_confidence)
                for bad in (call(0), dict(call(6), teams=[2]), dict(call(6), camera="corner_left")):
                    doc["calls"][0] = bad
                    path.write_text(json.dumps(doc))
                    with self.assertRaisesRegex(ValueError, "wrong gap schedule"):
                        detector.integrate(out, MATCH, main, result)
                (out / "tracks.parquet").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "wrong gap detection run"):
                    detector.integrate(out, MATCH, main, result)

    def test_detector_consumes_only_scheduled_crops_and_preserves_source_indices(self):
        from unittest.mock import MagicMock
        import sys

        app, cv, gpu = MagicMock(), MagicMock(), MagicMock()
        app.CORNER_MODEL_PATH = Path(detector.CORNER_MODEL)
        app.ROBOT_TRACK_TOP_CROP_ENABLED = False
        job = app.InferenceJob.view_detector.return_value
        job.config.sam3_export_scale = .5
        job._select_unified_detector.return_value = (job.corner_model, None, 1024)
        capture = cv.VideoCapture.return_value
        capture.retrieve.return_value = True, object()
        views = {name: MagicMock() for name in ENDS}
        for name, view in views.items():
            view.name = name
        seen = []

        def make_fn(view, plan, scale, offset):
            def detect(i, path, img):
                seen.append((view.name, i, plan.source_frames[i]))
                return []
            return detect

        job.make_frame_detect_fn.side_effect = make_fn
        schedule = {(6, "corner_right"): [1, 2], (24, "corner_left"): [3],
                    (24, "corner_right"): [2]}
        with patch.dict(sys.modules, {"torch": gpu, "cv2": cv, "web.field.detect_bridge": MagicMock()}):
            calls = detector.detect(app, "test", views, ENDS, list(range(0, 31, 6)), schedule, {})
        self.assertEqual(seen, [("corner_right", 1, 6), ("corner_left", 4, 24),
                                ("corner_right", 4, 24)])
        self.assertEqual([c["teams"] for c in calls], [[1, 2], [3], [2]])
        self.assertEqual(capture.retrieve.call_count, 2)
        self.assertEqual(capture.grab.call_count, 25)
        capture.release.assert_called_once()

        # Appearance must use native composite pixels even with a scaled,
        # top-cropped detector input. Keep the pixel and field rows paired.
        app.ROBOT_TRACK_TOP_CROP_ENABLED = True
        app.push_from_camera.return_value = (4, 3)
        bridge = MagicMock()
        bridge.corner_detection_weight.return_value = 1
        for view in views.values():
            view.crop = (75, 700, 500, 300)
            view.calibration.robot_track_top_crop = .1
        job.make_frame_detect_fn.side_effect = None
        job.make_frame_detect_fn.return_value.return_value = [
            ((10, 5, 90, 60), "red", None, .93), ((2, 3, 8, 9), "other", None, .91)]
        with patch.dict(sys.modules, {"torch": gpu, "cv2": cv, "web.field.detect_bridge": bridge}):
            calls = detector.detect(app, "test", views, ENDS, list(range(0, 31, 6)),
                                    schedule, {}, save_boxes=True)
        self.assertEqual(calls[0]["boxes"], [[95, 740, 255, 850]])
        self.assertEqual(calls[0]["detections"], [("red", 4., 3., .93)])

    def test_two_second_cutoff_counts_source_frames_and_keeps_open_ends(self):
        def plan(end, threshold=2):
            return detector.targets(MATCH, [sample(0), sample(end)], [6], threshold)

        self.assertFalse(plan(119))
        self.assertTrue(plan(119, .5))
        self.assertTrue(plan(120))
        self.assertTrue(detector.targets(MATCH, [sample(0)], [6], 2))
        self.assertFalse(detector.targets(MATCH, [sample(0)], [306], 2))
        for bad in (.4, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                plan(120, bad)
