import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy not installed")

from synoptic import camera_check as check, models, worker


# A made-up season, so that nothing here depends on a real game.
FIELD = dict(size=[14., 7.], shapes=[[[4, 3], [5, 3], [5, 4]]],
             tags={"1": [0, 2, 1], "2": [14, 5, 1], "3": [7, 7, 1]})


def camera(x=7., y=-9., z=5., f=700., k1=-.05, aim=(7., 3., 0.), **kwargs):
    ahead = np.subtract(aim, (x, y, z)) / np.linalg.norm(np.subtract(aim, (x, y, z)))
    right = np.cross(ahead, (0, 0, 1)) / np.linalg.norm(np.cross(ahead, (0, 0, 1)))
    R = np.array([right, np.cross(ahead, right), ahead])
    angle = np.arccos((np.trace(R) - 1) / 2)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return dict(dict(kind="pinhole", K=[[f, 0, 640], [0, f, 300], [0, 0, 1]], D=[k1, 0, 0, 0, 0],
                     rvec=(axis / (2 * np.sin(angle)) * angle).tolist(),
                     tvec=(-R @ (x, y, z)).tolist(), box=[0, 0, 1280, 600]), **kwargs)


def boxes(cam, spots, wide=.9):
    """Robots facing the camera at the given places."""
    view, rows = check.View(cam), []
    for x, y in spots:
        left, right = view.project([(x - wide / 2, y, 0), (x + wide / 2, y, 0)])
        rows.append([left[0], right[0], (left[1] + right[1]) / 2])
    return rows


SPOTS = [(x, y) for x in np.linspace(2, 12, 8) for y in np.linspace(1, 6, 5)]


def main(cam=None, spots=SPOTS, wide=.9):
    cam = cam or camera()
    return dict(camera=cam, field=FIELD, note="refitted", robots=boxes(cam, spots, wide))


def second(cam=None, **kwargs):
    return dict(dict(camera=cam or camera(), field=FIELD, note="", picture=[0, 0, 1280, 600]), **kwargs)


class CameraCheck(unittest.TestCase):
    def verdict(self, *args):
        result = check.judge(*args)
        json.dumps(result, allow_nan=False)
        return result["verdict"], result["reason"]

    def test_pictures_and_floor_agree(self):
        points = np.array([(1, 1), (7, 3), (13, 6)], float)
        for cam in (camera(), camera(kind="fisheye", D=[.02, -.01, 0, 0]), camera(origin=[0, 40])):
            view = check.View(cam)
            back = view.floor(view.project(np.c_[points, np.zeros(3)]))
            np.testing.assert_allclose(back, points, atol=1e-3)
        self.assertTrue(np.isnan(check.View(camera()).floor([(640, -4000)])).all())
        with self.assertRaisesRegex(ValueError, "tangential"):
            check.View(camera(D=[0, 0, .01, 0, 0]))

    def test_same_camera_in_a_cropped_picture(self):
        cropped = camera(origin=[0, 100], box=[0, 100, 1280, 600])
        cropped["K"][1][2] -= 100
        self.assertEqual(self.verdict(main(), second(cropped))[0], check.CONFIRMED)

    def test_wrong_cameras_are_shown_to_a_person(self):
        for wrong in (camera(x=8, aim=(8, 3, 0)), camera(aim=(8, 3, 0)), camera(f=770),
                      camera(x=7, y=16, aim=(7, 4, 0))):
            for pair in ((main(), second(wrong)), (main(wrong), second())):
                verdict, reason = self.verdict(*pair)
                self.assertEqual(verdict, check.LOOK)
                self.assertIn("m apart", reason)

    def test_missing_tools_and_other_fields(self):
        verdict, reason = self.verdict(main(), dict(camera=None, note="no field file for 2031"))
        self.assertEqual(verdict, check.LOOK)
        self.assertIn("no field file for 2031", reason)
        lost = dict(main(), camera=None, robots=[], note="too few field points agree")
        self.assertIn("Crabbots has no camera", self.verdict(lost, second())[1])
        for other in (dict(FIELD, size=[16., 7.]), dict(FIELD, tags={**FIELD["tags"], "1": [0, 3, 1]}),
                      dict(FIELD, tags={})):
            self.assertIn("different field files", self.verdict(main(), second(field=other))[1])
        verdict, reason = self.verdict(main(), second(note="Parallax refused its own camera: moved"))
        self.assertEqual(verdict, check.CONFIRMED)
        self.assertIn("refused", reason)

    def test_robots(self):
        aside = main(spots=[(x, y + 4) for x, y in SPOTS])
        reason = self.verdict(aside, dict(second(note="it found none"), camera=None))[1]
        self.assertNotIn("outside", reason)
        for robots, words in ((main(spots=[(x, y + 4) for x, y in SPOTS]), "outside the field"),
                              (main(wide=2.), "2.0 m wide"), (main(wide=.4), "0.4 m wide")):
            verdict, reason = self.verdict(robots, second())
            self.assertEqual(verdict, check.LOOK)
            self.assertIn(words, reason)
        doubled = main()
        doubled["robots"] += [[a, b, 700.] for a, b, _ in doubled["robots"]]
        self.assertEqual(self.verdict(doubled, second())[0], check.CONFIRMED, "a side view below")
        verdict, reason = self.verdict(main(spots=SPOTS[:5]), second())
        self.assertEqual(verdict, check.CONFIRMED)
        self.assertIn("too few robots", reason)

    def test_pixel_errors_are_never_used(self):
        self.assertNotIn("rms", Path(check.__file__).read_text().split("def judge")[1].split("def ")[0])

    def test_boxes_before_the_field_filter(self):
        calib = SimpleNamespace(valid=True, usable=lambda p: np.array([True]),
                                floor=SimpleNamespace(M=np.diag([2., 2., 1.])))
        d = SimpleNamespace(conf=.9, alliance="red", xyxy=(10, 0, 20, 30), ground_px=np.array([15., 28.]))
        spy = check.Boxes(lambda *args: "unchanged", .3)
        self.assertEqual(spy(d, calib, (1, 1), []), "unchanged")
        d.conf = .1
        spy(d, calib, (1, 1), [])
        self.assertEqual(spy.sample(), [[20., 40., 56.]])

    def command(self, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        (out / "camera.json").write_text(json.dumps(main()))
        (out / "request.json").write_text(json.dumps(dict(path="none.mp4", match=dict(match_key="2031xx_qm1"))))
        done = subprocess.run([sys.executable, "-m", "synoptic.camera_check", str(out / "request.json"),
                               str(out), *extra], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[1])
        return done.stdout, json.loads((out / "camera_check.json").read_text())

    def test_command_without_parallax(self):
        for extra, words in (((), "--cascade"), (("--parallax", "/nowhere"), "no Parallax in")):
            log, result = self.command(*extra)
            self.assertIn("Camera check: look at it", log)
            self.assertIn(words, result["reason"])

    def test_worker_survives_a_broken_check(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                worker.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 1)):
            result = worker.inspect_camera(Path(tmp) / "request.json", Path(tmp), None, None, 0)
            self.assertEqual(result["verdict"], check.LOOK)
            (Path(tmp) / "camera_check.json").write_text(json.dumps(dict(
                check.judge(main(), dict(camera=None, note="it did not finish")), tag_search="", picture=None)))
            result = worker.inspect_camera(Path(tmp) / "request.json", Path(tmp), None, None, 0)
            self.assertIn("did not finish", result["reason"])

    def moments(self, *kinds):
        """o = still, m = moved but followed, w = moved and not followed, x = another picture"""
        near, far = dict(middle_m=.02, far_share=0.), dict(middle_m=.8, far_share=.9)
        return [dict(t=5. * i, readable=k != "x", fixed=near if k == "o" else far,
                     used=far if k == "w" else near) for i, k in enumerate("".join(kinds))]

    def test_movement(self):
        def verdict(kinds):
            result = check.judge(main(), second(), self.moments(kinds))
            json.dumps(result, allow_nan=False)
            return result["verdict"], result["reason"]
        for fine in ("o" * 30, "ooxxxxxoo", "oowwoo", "ooxwxwxoo", "o" * 20 + "xxxxx"):
            self.assertEqual(verdict(fine)[0], check.CONFIRMED, fine)
        for bad, words in (("o" * 16 + "www", "from 1:20"), ("oowxwxxw", "from 0:10"),
                           ("oooxxxxxxoo", "from 0:15 the main picture")):
            result = verdict(bad)
            self.assertEqual(result[0], check.LOOK, bad)
            self.assertIn(words, result[1])
        self.assertIn("tracker followed it", verdict("oommmmm")[1])

    def test_drift(self):
        view, picture = check.View(camera()), np.array([0, 0, 1280, 600])
        moved = np.array([[1, 0, 40.], [0, 1, 0], [0, 0, 1]])
        self.assertFalse(check.close(check.drift(view, FIELD, picture, moved, np.eye(3))))
        self.assertLess(check.drift(view, FIELD, picture, moved, moved)["middle_m"], .01)

    def test_register(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV not installed")
        rng = np.random.default_rng(0)
        def scene():
            return cv2.resize(rng.integers(0, 255, (60, 120, 3), np.uint8), (960, 480),
                              interpolation=cv2.INTER_CUBIC)
        one = scene()
        moved = cv2.warpAffine(one, np.float32([[1, 0, 30], [0, 1, 5]]), (960, 480))
        np.testing.assert_allclose(check.warp([(500., 200.)], check.register(one, moved)), [(470, 195)], atol=1)
        self.assertIsNone(check.register(one, scene()))
        self.assertIsNone(check.register(one, np.zeros_like(one)))

    def test_worker_keeps_the_verdict(self):
        for broken in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "config.yaml").write_text("")
                (root / "match.mp4").write_bytes(b"video")
                commands = []

                def run(command, **kwargs):
                    commands.append(command)
                    out = Path(command[-1])
                    if command[2] == "synoptic.crabbots":
                        self.assertIn("--check-camera", command)
                        (out / "camera.json").write_text(json.dumps(main()))
                        if broken:
                            raise subprocess.CalledProcessError(1, "crabbots")
                    else:
                        with patch("builtins.print"):
                            check.run(None, json.loads(Path(command[3]).read_text()), out)

                db = sqlite3.connect(":memory:")
                db.row_factory = sqlite3.Row
                db.execute("CREATE TABLE workspace(id INTEGER PRIMARY KEY, snapshot TEXT)")
                worker.setup(db)
                video = root / "match.mp4"
                match = dict(match_key="2031xx_qm1", alliances=dict(red=[1, 2, 3], blue=[4, 5, 6]))
                state = dict(matches=[match], inputs=[dict(
                    status="queued", matches=["2031xx_qm1"], sha256=models.sha256(video), path=str(video), fps=30)])
                with patch.object(worker.subprocess, "run", run), patch("builtins.print"), \
                        patch.object(worker, "normalize", return_value=dict(observations=1)):
                    worker.process(db, root, state, (root, root), 60, check_camera=True)
                row = db.execute("SELECT * FROM analyses").fetchone()
                details = json.loads(row["details"])
                self.assertEqual(row["status"], "retry" if broken else "complete")
                self.assertEqual("error" in details, broken)
                self.assertEqual(details["camera_check"]["verdict"], check.LOOK)
                self.assertIn("--cascade", details["camera_check"]["reason"])
                self.assertEqual(len(commands), 2)

    def test_picture(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed")
        picture = check.draw(np.zeros((600, 1280, 3), np.uint8),
                             [(camera(), check.ORANGE, "one"), (camera(f=770), check.BLUE, "two")], FIELD, "a reason")
        for color in (check.ORANGE, check.BLUE):
            self.assertGreater((picture[120:] == color).all(2).sum(), 500)


if __name__ == "__main__":
    unittest.main()
