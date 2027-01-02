import unittest
import json
from pathlib import Path
import tempfile

try:
    import cv2
    import torch
    import numpy as np
except ModuleNotFoundError:
    torch = None
else:
    from synoptic.sft_registration import registered_grid, sample, reference_pixels, motion_support
    from synoptic.sft_localize import peaks
    from synoptic.sft_registration import check_split, evaluation_inputs, PAIRS, HOPPER, local_maxima
    from synoptic.sft_registration import project_batch, checkpoint_digests, bumper_pixels
    from synoptic.sft_registration import half_meter_mass, smooth_peaks, compare


@unittest.skipIf(torch is None, "requires torch and OpenCV")
class RegistrationTests(unittest.TestCase):
    def test_plate_ablation_requires_foreground(self):
        from synoptic.sft_backbone import BumperPyramid, background_plate
        clip = torch.arange(9, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 2, 2)
        torch.testing.assert_close(background_plate(clip, 1), clip[:1])
        torch.testing.assert_close(background_plate(clip, 3), clip[4:5])
        for count in (0, 32):
            with self.assertRaisesRegex(ValueError, "background samples"):
                background_plate(clip, count)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            for foreground, count in ((False, 0), (True, 32), (True, -1)):
                model = BumperPyramid(foreground=foreground)
                torch.save(dict(architecture=dict(foreground=foreground), model=model.state_dict()),
                           checkpoint)
                with self.assertRaisesRegex(ValueError, "plate samples"):
                    compare(root, checkpoint, root / "out.json", device="cpu", plate_samples=count)
                self.assertFalse((root / "out.json").exists())

    def test_spaced_single_curie_rejects_renamed_selection_match(self):
        from synoptic.sft_registration import CURIE
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"must fail before model loading")
            output = root / "replay.json"
            manifest = dict(training=[], validation=["renamed.npz"],
                            sources={"renamed.npz": {"key": CURIE}})
            (root / "manifest.json").write_text(json.dumps(manifest))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "checkpoint selection"):
                    compare(root, checkpoint, output, device="cpu", decoders=True, boxes=True,
                            raw_crop=True, trajectory=True, spaced_only=True)
                self.assertFalse(output.exists())

    def test_spaced_only_requires_raw_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "replay.json"
            for options in (dict(raw_crop=True), dict(trajectory=True),
                            dict(raw_crop=True, trajectory=True, boxes=True)):
                with self.assertRaises(ValueError):
                    compare(root, root / "best.pt", output, spaced_only=True, **options)
                self.assertFalse(output.exists())
            output.touch()
            with self.assertRaises(FileExistsError):
                compare(root, root / "best.pt", output, spaced_only=True)

    def test_smoothing_preserves_unsupported_peaks_and_phases(self):
        rows = [[[x, 2., 0, -3.]] for x in (1., 1.4, 1.6)]
        result = smooth_peaks(rows, [3])
        self.assertTrue(1.3 < result[1][0][0] < 1.4)
        self.assertEqual(result[1][0][1:], [2., 0, -3.])
        self.assertEqual(smooth_peaks(rows, [2, 1]), rows)
        self.assertEqual(rows[1][0][0], 1.4)
        rows[0].append([1.1, 2., 0, -3.])
        self.assertEqual(smooth_peaks(rows, [3]), rows)
        rows[2][0][2] = 1
        self.assertEqual(smooth_peaks(rows, [3]), rows)
        rows[1] = []
        self.assertEqual(smooth_peaks(rows, [3]), rows)
        with self.assertRaisesRegex(ValueError, "phase"):
            smooth_peaks(rows, [2])

    def test_consensus_needs_unique_bilateral_support(self):
        from synoptic.sft_registration import consensus_peaks
        rows = [[[x, 2., 0, -3.]] for x in (1., 1.25, 2.1, 1.75, 2.)]
        result = consensus_peaks(rows, [5])
        self.assertAlmostEqual(result[2][0][0], 1.7)
        self.assertEqual(result[2][0][1:], rows[2][0][1:])
        self.assertEqual(rows[2][0][0], 2.1)
        self.assertEqual(consensus_peaks(rows, [3, 2]), rows)
        self.assertEqual(consensus_peaks(rows, [5]), result)
        with self.assertRaisesRegex(ValueError, "phase"):
            consensus_peaks(rows, [4])
        for index, replacement in ((0, []), (1, [[1.25, 2., 1, -3.]]),
                                   (2, []), (3, rows[3]*2), (4, [[1.6, 2., 0, -3.]]),
                                   (2, rows[2] + [[1., 2., 1, -3.]])):
            changed = rows[:]
            changed[index] = replacement
            self.assertEqual(consensus_peaks(changed, [5]), changed)

    def test_disk_integrates_only_supported_same_color(self):
        scores = torch.full((1, 121, 2), -torch.inf)
        scores[0, 60] = 0.
        scores[0, 64, 0] = 0.
        scores[0, 65, 0] = 0.
        mass = half_meter_mass(scores, 11)
        torch.testing.assert_close(mass[0, 60].exp(), torch.tensor([2., 1.]))
        self.assertTrue(mass[0, 61].isneginf().all())
        with self.assertRaises(ValueError):
            half_meter_mass(scores, 10)

    def test_mixture_preserves_shared_support_and_normalization(self):
        class Fixed:
            stride = 1

            def __init__(self, center):
                self.center = center

            def __call__(self, rgb):
                probs = torch.tensor([.9, .1])
                return (probs.flip(0) if self.center else probs).log().expand(1, 2, 1, 2)

        rgb = torch.zeros(1, 3, 1, 2)
        edge = {"box": torch.tensor([[[0., 0.], [1., 0.], [-1., 0.]]])}
        center = {"box": torch.tensor([[[0., 0.], [2., 0.], [1., 0.]]])}
        models = [Fixed(False), Fixed(True)]
        for mixture, expected in ((False, .3), (True, .5)):
            scores = project_batch(models, rgb, edge, center_pixels=center, mixture=mixture)["box"]
            torch.testing.assert_close(scores[0, 0].exp(), torch.full((2,), expected))
            self.assertTrue(scores[0, 1:].isneginf().all())
        mirrored = project_batch(models[:1], rgb, edge, mirror=True, mixture=True)["box"]
        torch.testing.assert_close(mirrored[0, :2].exp(), torch.full((2, 2), .5))

    def test_phase_shift_alignment(self):
        class Ramp:
            stride = 4

            def __call__(self, rgb):
                return rgb[:, :2, ::4, ::4].float()

        v = torch.arange(24)
        rgb = (v[:, None] + 2*v).expand(1, 3, 24, 24)
        points = torch.tensor([[[2., 2.], [3., 3.]]])
        # Translation changes normalization but not the ramp's local slope.
        actual = project_batch([Ramp()], rgb, {"a": points}, phases=True)["a"]
        torch.testing.assert_close(actual[:, 1] - actual[:, 0], torch.full((1, 2), 12.))
        self.assertEqual(points[0, 0].tolist(), [2., 2.])

    def test_projected_silhouette(self):
        self.camera.update(k1=0., k2=0.)
        uv = bumper_pixels(self.camera, self.xy, 0.)
        # Orthographic in the plane z=0 here: yaw-averaged half extent.
        extent = .45 * np.mean([1., np.cos(np.pi/8)+np.sin(np.pi/8), np.sqrt(2),
                                np.cos(np.pi/8)+np.sin(np.pi/8)])
        np.testing.assert_allclose(uv, [[760., 240 + 40*(4+extent), 1.]])
        center = bumper_pixels(self.camera, self.xy, 0., center=True)
        self.assertLess(center[0, 1], uv[0, 1])
        a, b = registered_grid(self.record, [2, 5], self.xy, 0., clearance=.04)
        np.testing.assert_allclose(b-a, [[-1., 0.]])
        for offset, clearance in ((.35, .04), (0., -.01)):
            with self.assertRaises(ValueError):
                list(registered_grid(self.record, [2], self.xy, offset, clearance=clearance))

    def test_mixed_stride_uses_same_image_coordinates_in_both_orders(self):
        class Ramp:
            def __init__(self, stride):
                self.stride = stride

            def __call__(self, rgb):
                return rgb[:, :2, ::self.stride, ::self.stride].float()

        images = torch.arange(24).reshape(1, 1, 2, 12).expand(1, 3, 2, 12)
        points = torch.tensor([[[4., 0.], [6., 0.], [float("nan"), 0.]]])
        models = [Ramp(4), Ramp(2)]
        for mirror in (False, True):
            def run(order):
                return project_batch(order, images, {"view": points / order[0].stride}, mirror)["view"]
            expected = (run(models[:1]) + run(models[1:])) / 2
            self.assertTrue(expected[:, :2].isfinite().all())
            self.assertTrue(expected[:, 2].isneginf().all())
            torch.testing.assert_close(run(models), expected)
            torch.testing.assert_close(run(models[::-1]), expected)
        models[1].center = True
        with self.assertRaisesRegex(ValueError, "aligned"):
            run(models)
        def view(x):
            return {"a": torch.tensor([[[x, 0.]]])}
        mixed = project_batch(models, images, view(1.), center_pixels=view(2.))["a"]
        expected = (project_batch(models[:1], images, view(1.))["a"] +
                    project_batch([Ramp(2)], images, view(4.))["a"]) / 2
        torch.testing.assert_close(mixed, expected)

    def test_mirror_uses_input_pixel_center(self):
        class Ramp:
            stride = 4

            def __call__(self, rgb):
                return rgb[:, :2, ::4, ::4].float()

        images = torch.arange(12).expand(1, 3, 4, 12)
        uv = torch.tensor([[[1., 0.], [2., 0.]]])
        plain = project_batch([Ramp()], images, {"main": uv})["main"]
        both = project_batch([Ramp(), Ramp()], images, {"main": uv}, True)["main"]
        # x=4 is x=7 in the mirrored image, between stride-four samples.
        torch.testing.assert_close(both[0, :, 0], plain[0, :, 0] - 1.5)
        self.assertEqual(uv[0, 0, 0], 1.)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            checkpoint_digests([Path(__file__)] * 2)

    def test_no_repeat_on_sloping_shoulder(self):
        xy = torch.stack((torch.arange(12)*.125, torch.zeros(12)), dim=1)
        scores = torch.stack((-torch.arange(12.), -torch.arange(12.).flip(0)-20), dim=-1)[None]
        rows, = peaks(scores.masked_fill(~local_maxima(scores, 1), -torch.inf), xy)
        self.assertEqual([row[0] for row in rows], [0., 1.375])
        with self.assertRaises(ValueError):
            local_maxima(scores, 5)

    def test_pinned_replay_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha, video, truth, count, fps = PAIRS[HOPPER]
            config = dict(key=HOPPER, sha256=sha, video=video, fps=fps)
            result = dict(sha256=sha, frame_count=count, fps=fps)
            request = root / f"paired/{HOPPER}/request.json"
            request.parent.mkdir(parents=True)
            request.write_text(json.dumps(dict(sha256=sha, match={})))
            labels = root / f"parallax/data/eval/ground_truth/{HOPPER}"
            labels.mkdir(parents=True)
            for i in range(6):
                (labels / f"{i}.json").touch()
            m, _ = evaluation_inputs(root, config, result)
            self.assertEqual(m["video"]["fingerprint"], truth)
            with self.assertRaises(ValueError):
                evaluation_inputs(root, dict(config, video="wrong"), result)
            with self.assertRaises(ValueError):
                evaluation_inputs(root, config, dict(result, frame_count=count+1))
            for key in ("other", HOPPER):
                (root / "manifest.json").write_text(json.dumps(dict(
                    training=[], validation=["renamed"], sources={"renamed": {"key": key}})))
                if key == HOPPER:
                    with self.assertRaises(ValueError):
                        check_split(root / "best.pt", HOPPER)
                else:
                    check_split(root / "best.pt", HOPPER)

    def test_rectified_grid(self):
        camera = dict(K=[[600,0,640],[0,600,240],[0,0,1]], D=[-.1,0,0,0,0])
        raw, = registered_grid(self.record, [2], self.xy, 0)
        corrected, = registered_grid(self.record, [2], self.xy, 0, rectify=camera)
        self.assertTrue((corrected > raw).all())

    def test_paths_respect_phase_color_and_missing_cells(self):
        field = torch.full((5, 18, 2), -10.)
        field[0, 0, 0] = -1
        field[3, 0, 0] = -torch.inf
        result = motion_support(field, [2, 3], ny=2)
        self.assertGreater(result[1, 0, 0], result[1, 0, 1])
        self.assertEqual(result[1, -1, 0], result[1, -1, 1])
        self.assertEqual(result[2, 0, 0], result[2, 0, 1])
        self.assertTrue(result[3, 0, 0].isneginf())
        with self.assertRaises(ValueError):
            motion_support(field, [3], ny=2)

    def test_color_limit_and_local_refinement(self):
        xy = torch.tensor([[0.,0.],[.25,0.],[2.,0.],[4.,0.]])
        scores = torch.tensor([[[0.,-9.],[0.,-9.],[-1.,-9.],[-4.,-2.]]])
        row, = peaks(scores, xy, color_cap=1, refine=True)
        self.assertEqual(len(row), 2)
        self.assertAlmostEqual(row[0][0], .125)
        self.assertEqual(row[1][:3], [4.,0.,1.])
        self.assertEqual(peaks(scores.fill_(-torch.inf), xy, refine=True), [[]])

    def setUp(self):
        self.camera = dict(f=200, cx=640, cy=240, k1=-.1, k2=.04,
                           rvec=[0., 0., 0.], tvec=[0., 0., 5.])
        self.xy = np.array([[3., 4.]])
        self.record = dict(space="field", references=[dict(name="a", camera=self.camera)],
                           registrations=[dict(frame=2, ref="a", M=np.eye(3)),
                                          dict(frame=5, ref="a", M=[[1,0,8],[0,1,0],[0,0,1]])])

    def test_offset_and_lens(self):
        actual = reference_pixels(self.camera, self.xy, .35)
        expected, _ = cv2.projectPoints(np.array([[2.79, 3.72, 0.]]), np.zeros(3),
                                        np.array([0.,0.,5.]), np.array([[200.,0,640],[0,200,240],[0,0,1]]),
                                        np.array([-.1,.04,0.,0.,0.]))
        np.testing.assert_allclose(actual[:, :2], expected[:, 0])
        self.camera.update(k1=-.5, k2=0.)
        self.assertTrue(np.isnan(reference_pixels(self.camera, self.xy, 0)[0, 0]))

    def test_intervals_and_direction(self):
        missing, first, last, changed = registered_grid(self.record, [1,2,4,5], self.xy, 0)
        self.assertTrue(np.isnan(missing).all())
        np.testing.assert_array_equal(first, last)
        np.testing.assert_allclose(changed-first, [[-1., 0.]])
        fine, = registered_grid(self.record, [5], self.xy, 0, stride=2)
        np.testing.assert_allclose(fine, changed * 2)
        self.record["registrations"][1]["frame"] = 2
        with self.assertRaises(ValueError):
            list(registered_grid(self.record, [2], self.xy, 0))

    def test_sampling(self):
        pixels = torch.tensor([[[.5, .5], [float("nan"), 0.], [1., 2.]]])
        values = sample(torch.arange(8.).reshape(1,2,2,2), pixels)
        torch.testing.assert_close(values[0, 0], torch.tensor([1.5, 5.5]))
        self.assertTrue(values[0, 1:].isneginf().all())
