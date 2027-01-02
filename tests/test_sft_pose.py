import math
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from synoptic.sft_pose import FieldPose, angle_error, axes, footprint, measure, objective, run, scene
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class PoseTests(unittest.TestCase):
    def test_guard_symmetry_and_abstention(self):
        from synoptic.sft_guard import ConflictGuard
        guard = ConflictGuard().eval()
        out = torch.ones(1, 5, 6, 3)
        vectors = torch.randn(1, 2, 5, 6, 2)
        valid = torch.ones_like(vectors[..., :1], dtype=torch.bool)
        self.assertTrue(torch.equal(guard(out, vectors, valid), guard(out, -vectors.flip(1), valid)))
        with torch.no_grad():
            guard.net[-1].weight.zero_()
            guard.net[-1].bias.fill_(1)
        valid[:, 1, :2] = False
        result = guard(out, vectors, valid)
        torch.testing.assert_close(result[..., 0], out[..., 0])
        torch.testing.assert_close(result[:, :2], out[:, :2])
        self.assertEqual(result[:, 2:, :, 1:].count_nonzero(), 0)
        with self.assertRaisesRegex(ValueError, "two camera"):
            guard.train()(out, vectors[:, :1], valid[:, :1])

    def test_guarded_main_only_recording(self):
        from synoptic.sft_guard import GuardedPose
        model = GuardedPose(FieldPose(late=True))
        rgb, matrices, grid, *_ = scene(1, "cpu")
        args = (rgb[:, :1], matrices[:, :1], torch.ones(1, 1, dtype=torch.bool), grid)
        expected = model.pose(*args, veto=True)
        for _ in range(2):
            model.train()
            self.assertFalse(model.pose.training)
            self.assertTrue(model.guard.training)
            torch.testing.assert_close(model.eval()(*args), expected, equal_nan=True)

    def test_guard_training_and_camera_turns(self):
        from synoptic.sft_guard import train
        marked = torch.ones(1, 6, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "quarter turns"):
            scene(1, "cpu", marked=marked, turns=marked.long()*3)
        torch.manual_seed(57)
        conflict = scene(1, "cpu", marked=marked, cue="conflict")[0]
        torch.manual_seed(57)
        equivalent = scene(1, "cpu", marked=marked, turns=marked.long()*2)[0]
        torch.testing.assert_close(conflict, equivalent)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"pose.pt", Path(tmp)/"guard.pt"
            torch.save(dict(late=False), source)
            with self.assertRaisesRegex(ValueError, "directed late"):
                train(source, output, device="cpu")
            self.assertFalse(output.exists())
            torch.save(dict(late=True, directed=True, wide=False, weight=.25,
                            model=FieldPose(late=True).state_dict()), source)
            report = train(source, output, steps=2, device="cpu", batches=1, conservative=True)
            self.assertEqual(report["synthetic"]["conflict_2"]["total"], 96)
            self.assertEqual(report["baseline"]["stress_1"], report["synthetic"]["stress_1"])
            self.assertLessEqual(report["quarter_guard"], report["quarter_veto"])
            self.assertLessEqual(report["quarter_veto"], report["quarter_raw"])
            with self.assertRaises(FileExistsError):
                train(source, output, device="cpu")
            from synoptic.sft_selector import restore, train as fit
            dest = Path(tmp)/"selector.pt"
            result = fit(source, output, dest, steps=2, batches=1, device="cpu",
                         conservative=True, threshold=.95)
            self.assertEqual(torch.load(dest, weights_only=True)["threshold"], .95)
            restored = restore(source, dest)
            self.assertAlmostEqual(restored.guard.cutoff, math.log(19))
            rgb, matrices, grid, *_ = scene(1, "cpu")
            valid = torch.tensor([[True, False]])
            single = restored.pose(rgb[:, :1], matrices[:, :1], valid[:, :1], grid, veto=True)
            matrices[:, 1] = float("nan")
            for _ in range(2):
                torch.testing.assert_close(restored(rgb, matrices, ~valid | valid, grid),
                                           single, equal_nan=True)
            for key in ("cue_1", "cue_2"):
                self.assertEqual(result["baseline"]["partial"][key]["hits"],
                                 result["selected"]["partial"][key]["hits"])
            with self.assertRaises(FileExistsError):
                fit(source, output, dest, device="cpu")
            torch.save(dict(late=True, directed=True), source)
            with self.assertRaisesRegex(ValueError, "matching"):
                restore(source, dest)
            with self.assertRaisesRegex(ValueError, "matching"):
                fit(source, output, Path(tmp)/"wrong.pt", device="cpu")

    def test_lone_cue_never_overrides_veto_or_known_heading(self):
        from synoptic.sft_selector import CueSelector, ConflictGuard
        model = CueSelector(ConflictGuard()).eval()
        with torch.no_grad():
            for net, bias in ((model.detector.net, 1), (model.guard.net, -1)):
                net[-1].weight.zero_()
                net[-1].bias.fill_(bias)
        out = torch.tensor([[[[1., .3, 0.], [2., 0., 0.], [3., .6, 0.], [4., .4, 0.]]]])
        v = torch.zeros(1, 2, 1, 4, 2)
        v[:, 0, ..., 0] = .8
        v[:, 1, :, 3, 1] = .7
        valid = torch.ones_like(v[..., :1], dtype=torch.bool)
        expected = out.clone()
        expected[0, 0, 0, 1] = .8
        torch.testing.assert_close(model(out, v, valid), expected)
        with self.assertRaisesRegex(ValueError, "threshold"):
            CueSelector(ConflictGuard(), threshold=1)
        strict = CueSelector(ConflictGuard(), threshold=.95).eval()
        strict.load_state_dict(model.state_dict())
        torch.testing.assert_close(strict(out, v, valid), out)
        torch.testing.assert_close(model(out, v.flip(1), valid), expected)
        torch.testing.assert_close(model(expected, v, valid), expected)
        torch.testing.assert_close(model(out, v[:, :1], valid[:, :1]), out)
        valid[:, 1] = False
        torch.testing.assert_close(model(out, v, valid), out)
        with self.assertRaisesRegex(ValueError, "visibility"):
            scene(1, "cpu", cue_views=valid)

    def test_quarter_turn_and_ambiguity(self):
        yaw = torch.tensor([-1., 89., 179.]).deg2rad()
        self.assertLess(angle_error(axes(footprint(yaw)), yaw[0]).max(), 1e-5)
        self.assertTrue(axes(torch.tensor([[0., 0.], [float("inf"), 1.]])).isnan().all())

    def test_directed_wrap_and_cue_removal(self):
        yaw = torch.tensor([359., 89., 179.]).deg2rad()
        predictions = axes(torch.stack((yaw.cos(), yaw.sin()), -1), directed=True)
        error = angle_error(predictions, torch.tensor(1.).deg2rad(), directed=True)
        torch.testing.assert_close(error.rad2deg(), torch.tensor([2., 88., 178.]), atol=.001, rtol=0)
        self.assertTrue(axes(torch.zeros(1, 2), directed=True).isnan().all())
        marked = torch.ones(2, 6, dtype=torch.bool)
        torch.manual_seed(47)
        a = scene(2, "cpu", marked=marked)
        torch.manual_seed(47)
        b = scene(2, "cpu", marked=~marked)
        torch.testing.assert_close(a[1:], b[1:])
        self.assertFalse(torch.equal(a[0], b[0]))
        torch.manual_seed(47)
        conflict = scene(2, "cpu", marked=marked, cue="conflict")
        torch.testing.assert_close(a[1:], conflict[1:])
        torch.testing.assert_close(a[0][:, 0], conflict[0][:, 0])
        self.assertFalse(torch.equal(a[0][:, 1], conflict[0][:, 1]))
        torch.manual_seed(47)
        yellow = scene(2, "cpu", marked=marked, cue="yellow")
        torch.testing.assert_close(a[1:], yellow[1:])
        self.assertFalse(torch.equal(a[0], yellow[0]))
        torch.manual_seed(47)
        magenta = scene(2, "cpu", marked=marked, cue="magenta")
        torch.testing.assert_close(a[1:], magenta[1:])
        torch.testing.assert_close(a[0][:, :, 2], magenta[0][:, :, 2])
        self.assertFalse(torch.equal(a[0], magenta[0]))
        with self.assertRaisesRegex(ValueError, "directed cue"):
            scene(2, "cpu", cue="conflict")
        with self.assertRaisesRegex(ValueError, "boolean"):
            scene(2, "cpu", marked=marked.float())

    def test_unmarked_penalizes_direction_and_counts_unmatched_false_peaks(self):
        grid = torch.tensor([[[0., 0.], [1., 0.]]])
        output = torch.tensor([[[[2., 1., 0.], [1., 0., 1.]]]])
        centers, yaw = torch.zeros(1, 1, 2), torch.zeros(1, 1)
        marked = torch.ones(1, 1, dtype=torch.bool)
        loss = objective(output, grid, centers, yaw, 1, marked=marked)
        self.assertGreater(objective(output, grid, centers, yaw, 1, marked=~marked), loss)
        accepted = []
        hits, angles = measure(output, grid, centers, yaw, 1, directed=True, accepted=accepted)
        self.assertEqual((hits, angles.item(), int(sum(accepted))), (1, 0., 2))

    def test_pose_channel_invariance(self):
        model = FieldPose(color_invariant=True).eval()
        rgb, h, grid, *_ = scene(2, "cpu", marked=torch.ones(2, 6, dtype=torch.bool))
        valid = torch.tensor([[True, True], [True, False]])
        a = model(rgb, h, valid, grid)
        b = model(rgb.roll(1, 2), h, valid, grid)
        self.assertTrue(a.isfinite().any())
        torch.testing.assert_close(a, b, equal_nan=True)

    def test_absent_and_permuted_cameras(self):
        model = FieldPose().eval()
        rgb, h, grid, centers, yaw = scene(2, "cpu")
        valid = torch.tensor([[True, True], [True, False]])
        a = model(rgb, h, valid, grid)
        b = model(rgb.flip(1), h.flip(1), valid.flip(1), grid)
        torch.testing.assert_close(a, b, equal_nan=True)
        self.assertTrue(a.isfinite().any())
        h[:, 0, 0] = h[:, 0, 1]
        h[:, 1].fill_(torch.nan)
        missing = model(rgb, h, valid, grid)
        self.assertTrue(missing.isnan().all())
        self.assertEqual(measure(missing, grid, centers, yaw, 1)[0], 0)
        with self.assertRaisesRegex(ValueError, "no camera support"):
            objective(missing, grid, centers, yaw, .25)

    def test_conflicting_camera_veto(self):
        from synoptic.sft_pose import veto_conflicts
        fused = torch.tensor([[[[2., .8, .1]]]]).expand(4, 1, 1, 3)
        vectors = torch.tensor([[[1., 0.], [x, 0.]] for x in [-1., -.49, -1., .6]])
        visible = torch.ones(4, 2, 1, 1, 1, dtype=torch.bool)
        visible[2, 1] = False
        result = veto_conflicts(fused, vectors[:, :, None, None], visible)
        torch.testing.assert_close(result[..., 0], fused[..., 0])
        self.assertTrue(axes(result[0, ..., 1:], directed=True).isnan().all())
        torch.testing.assert_close(result[1:], fused[1:])

    def test_late_fusion_masks_and_gate(self):
        torch.manual_seed(19)
        early = FieldPose().eval()
        torch.manual_seed(19)
        model = FieldPose(late=True).eval()
        rgb, h, grid, centers, yaw = scene(2, "cpu")
        valid = torch.tensor([[True, False], [False, False]])
        a = model(rgb, h, valid, grid)
        torch.testing.assert_close(a, early(rgb, h, valid, grid), equal_nan=True)
        torch.testing.assert_close(a, model(rgb, h, valid, grid, veto=True), equal_nan=True)
        with self.assertRaisesRegex(ValueError, "late fusion"):
            early(rgb, h, valid, grid, veto=True)
        with self.assertRaisesRegex(ValueError, "evaluation mode"):
            model.train()(rgb, h, valid, grid, veto=True)
        model.eval()
        self.assertTrue(a[1].isnan().all())
        valid[0, 1] = True
        a = model(rgb, h, valid, grid)
        b = model(rgb.flip(1), h.flip(1), valid.flip(1), grid)
        torch.testing.assert_close(a, b, equal_nan=True)
        objective(a, grid, centers, yaw, .25).backward()
        self.assertTrue(model.gate.weight.grad.isfinite().all())
        self.assertGreater(model.gate.weight.grad.abs().sum().item(), 0)
        h[:, :, 0, 2] += 1000
        self.assertTrue(model(rgb, h, valid, grid).isnan().all())

    def test_partial_field_without_visible_robot(self):
        model = FieldPose().eval()
        rgb, h, grid, centers, yaw = scene(1, "cpu")
        # Only a small corner projects into the image. All robots are offscreen.
        h[:] = torch.eye(3)
        h[:, :, :2, 2] = torch.tensor([124., 60.])
        centers[:] = torch.tensor([7., 3.])
        output = model(rgb, h, torch.tensor([[True, False]]), grid)
        self.assertTrue(output.isfinite().any() and output.isnan().any())
        for weight in (0., .25):
            loss = objective(output, grid, centers, yaw, weight)
            self.assertTrue(loss.isfinite())
            self.assertGreater(loss.item(), 0)
        self.assertEqual(measure(output, grid, centers, yaw, .25)[0], 0)

    def test_isolated_gradients_match_detection_control(self):
        torch.manual_seed(31)
        control = FieldPose()
        torch.manual_seed(31)
        joint = FieldPose(isolated=True)
        rgb, h, grid, centers, yaw = scene(2, "cpu")
        valid = torch.ones(2, 2, dtype=torch.bool)
        for model, weight in ((control, 0.), (joint, .25)):
            objective(model(rgb, h, valid, grid), grid, centers, yaw, weight).backward()
        for name, param in control.named_parameters():
            torch.testing.assert_close(param.grad, joint.get_parameter(name).grad)
        self.assertGreater(joint.angle_branch[-1].weight.grad.abs().sum().item(), 0)

    def test_nonfinite_centers_never_supply_pose_evidence(self):
        grid = torch.tensor([[[0., 0.], [1., 0.], [2., 0.], [3., 0.]]])
        output = torch.ones(1, 1, 4, 3)
        output[..., 0] = torch.tensor([torch.inf, -torch.inf, torch.nan, 0.])
        for _ in range(2):
            accepted = []
            hits, errors = measure(output, grid, grid, torch.zeros(1, 4), 1,
                                   directed=True, accepted=accepted)
            self.assertEqual((hits, len(errors), int(sum(accepted))), (1, 1, 1))

    def test_two_peaks_cannot_claim_one_reference(self):
        grid = torch.tensor([[[-.4, 0.], [.4, 0.]]])
        output = torch.tensor([[[[2., 1., 0.], [1., 0., 1.]]]])
        hits, angles = measure(output, grid, torch.zeros(1, 1, 2), torch.tensor([[math.pi/2]]), 1)
        self.assertEqual(hits, 1)
        self.assertLess(angles.item(), .001)

    def test_stress_preserves_reference_and_random_stream(self):
        with self.assertRaises(ValueError):
            scene(1, "cpu", 2)
        torch.manual_seed(31)
        clean = scene(2, "cpu")
        draw = torch.rand(1)
        torch.manual_seed(31)
        varied = scene(2, "cpu", .75)
        torch.testing.assert_close(torch.rand(1), draw)
        torch.testing.assert_close(clean[2:], varied[2:])
        self.assertFalse(torch.equal(clean[0], varied[0]))
        self.assertFalse(torch.equal(clean[1], varied[1]))

    def test_train_reload_and_reject_overwrite(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe"
            with self.assertRaises(ValueError):
                run(path, steps=0, device="cpu")
            with self.assertRaisesRegex(ValueError, "positive weight"):
                run(path, steps=1, device="cpu", weight=0, isolated=True)
            with self.assertRaisesRegex(ValueError, "joint"):
                run(path, steps=1, device="cpu", late=True, isolated=True)
            late = path.with_name("late")
            with self.assertRaisesRegex(ValueError, "positive weight"):
                run(late, steps=1, device="cpu", directed=True, weight=0)
            with self.assertRaisesRegex(ValueError, "requires directed"):
                run(late, steps=1, device="cpu", vary_cue=True)
            result = run(late, steps=2, device="cpu", late=True, directed=True, vary_cue=True,
                         color_invariant=True)
            self.assertTrue(result["vary_cue"])
            self.assertTrue(result["directed"])
            self.assertIn("false_headings", result["synthetic"]["unmarked_2"])
            self.assertNotIn("within10", result["synthetic"]["unmarked_2"])
            self.assertNotIn("within10", result["synthetic"]["conflict_2"])
            self.assertIn("false_headings", result["synthetic"]["conflict_2"])
            self.assertIn("within10", result["synthetic"]["yellow_1"])
            for key, report in result["veto"].items():
                self.assertEqual(report["hits"], result["synthetic"][key]["hits"])
                if key.endswith("_1"):
                    self.assertEqual(report, result["synthetic"][key])
            self.assertLessEqual(result["veto"]["conflict_2"]["false_headings"],
                                 result["synthetic"]["conflict_2"]["false_headings"])
            self.assertTrue(result["late"])
            state = torch.load(late / "pose.pt", weights_only=True)
            self.assertTrue(state["color_invariant"])
            model = FieldPose(late=True, color_invariant=state["color_invariant"])
            model.load_state_dict(state["model"])
            from synoptic.sft_pose import evaluate
            self.assertEqual(evaluate(model, state["weight"], 19027, "cpu", directed=True),
                             result["synthetic"])
            result = run(path, steps=2, wide=True, device="cpu", varied=True)
            self.assertEqual(result["synthetic"]["stress_1"]["total"], 768)
            self.assertEqual(result["synthetic"]["obstructed_2"]["total"], 768)
            FieldPose(True).load_state_dict(torch.load(path / "pose.pt", weights_only=True)["model"])
            with self.assertRaises(FileExistsError):
                run(path, steps=1, device="cpu")
