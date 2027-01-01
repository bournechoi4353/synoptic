import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    import cv2
    import numpy as np
except ModuleNotFoundError:
    torch = None
else:
    from synoptic.sft_pretrain import SCHEMA, train, jitter, BumperPyramid, point_loss, split
    from synoptic.sft_localize import peaks
    from synoptic.sft_pretrain import perspective, lens_warp, SAN_DIEGO
    from synoptic.sft_pretrain import read_cache, broadcast


@unittest.skipIf(torch is None, "requires torch and OpenCV")
class PretrainingTests(unittest.TestCase):
    def test_broadcast(self):
        rgb = torch.randint(256, (3, 3, 21, 31), dtype=torch.uint8)
        rgb[0].zero_()
        rgb[1].fill_(255)
        result = broadcast(rgb, torch.Generator().manual_seed(17))
        torch.testing.assert_close(result, broadcast(rgb, torch.Generator().manual_seed(17)))
        torch.testing.assert_close(result[:2], rgb[:2])
        self.assertFalse(torch.equal(result[2], rgb[2]))

    def test_center_anchor_uses_height_and_preserves_bottom_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2026hop_qm2.npz"
            for height in (12., 0.):
                np.savez(path, images=np.zeros((1, 240, 640, 3), dtype=np.uint8), indices=[7],
                         labels=json.dumps([[[40., 70., 0., .9, 32., height]]]),
                         meta=json.dumps(dict(key=path.stem, schema=SCHEMA)))
                if height:
                    self.assertEqual(read_cache(path, True)[1][0, 0, 1], 64)
                else:
                    with self.assertRaisesRegex(ValueError, "height"):
                        read_cache(path, True)
                self.assertEqual(read_cache(path)[1][0, 0, 1], 70)

    def test_spatial_mixers_keep_batches_independent(self):
        with self.assertRaisesRegex(ValueError, "stage"):
            BumperPyramid(mixer="unknown")
        rgb = torch.randint(256, (2, 3, 37, 77), dtype=torch.uint8)
        for mixer in ("wide", "axial"):
            model = BumperPyramid(context=True, mixer=mixer).eval()
            logits = model(rgb)
            self.assertEqual(logits.shape, (2, 2, 10, 20))
            torch.testing.assert_close(model(rgb[:1]), logits[:1], atol=1e-6, rtol=1e-5)
            logits.mean().backward()
            for param in model.parameters():
                self.assertTrue(param.grad.isfinite().all())

    def test_detail_head(self):
        with self.assertRaisesRegex(ValueError, "stride"):
            BumperPyramid(detail=True)
        options = dict(detail=True, context=True, stride=2, exchange=True)
        model = BumperPyramid(**options).eval()
        rgb = torch.randint(256, (1, 3, 21, 25), dtype=torch.uint8)
        logits = model(rgb)
        self.assertEqual(logits.shape, (1, 2, 11, 13))
        logits.mean().backward()
        self.assertGreater(model.up[0].weight.grad.abs().sum(), 0.)
        self.assertGreater(model.down[0].weight.grad.abs().sum(), 0.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detail.pt"
            torch.save(dict(model=model.state_dict(), architecture=options), path)
            torch.testing.assert_close(BumperPyramid.restore(path, "cpu")(rgb), logits)

    def test_radial_warp_alignment_and_crop(self):
        images = torch.zeros(3, 3, 120, 320, dtype=torch.uint8)
        images[:, :, 95, 283] = 255
        labels = torch.tensor([[283.,95.,1.,.7],[-1.,60.,1.,.7]]).expand(3, 2, 4)
        warped, points = lens_warp(images, labels, torch.tensor([-.08,.08,0.]),
                                   torch.tensor([.95,1.07,1.]))
        self.assertTrue(torch.equal(images[2], warped[2]))
        self.assertTrue((points[:, 1, 3] == 0).all())
        _, cropped = perspective(images, labels, torch.tensor([.08,-.08,0.]))
        self.assertTrue((cropped[:, 1, 3] == 0).all())
        for img, point in zip(warped, points[:, 0]):
            y, x = divmod(img[0].argmax().item(), 320)
            self.assertLess((point[:2] - torch.tensor([x,y])).norm(), 1.)
        with self.assertRaises(ValueError):
            lens_warp(images, labels, torch.ones(3), torch.ones(3))

    def test_subpixel_head_alignment_and_legacy_weights(self):
        with self.assertRaises(ValueError):
            BumperPyramid(stride=3)
        model = BumperPyramid(stride=2, context=True).eval()
        rgb = torch.zeros(1, 3, 19, 23, dtype=torch.uint8)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.arange(8.))
        logits = model(rgb)
        self.assertEqual(logits.shape, (1, 2, 10, 12))
        torch.testing.assert_close(logits[0, 1, :2, :2], torch.tensor([[4., 5.], [6., 7.]]))
        labels = torch.zeros(1, 6, 4)
        labels[0, 0] = torch.tensor([6., 2., 1., 1.])
        loss = point_loss(logits, labels, stride=2)
        field = model.field_scores(rgb, torch.eye(3)[None], torch.tensor([[6., 2.]]))
        torch.testing.assert_close(loss, -field[0, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save(dict(model=BumperPyramid().state_dict()), path)
            self.assertEqual(BumperPyramid.restore(path, "cpu").stride, 4)

    def test_projective_alignment(self):
        image = torch.zeros(2, 3, 80, 160, dtype=torch.uint8)
        image[:, :, 65, 123] = 255
        labels = torch.tensor([123., 65., 1., .8]).expand(2, 6, 4)
        warped, points = perspective(image, labels, torch.tensor([.08, -.08]))
        for img, p in zip(warped, points[:, 0]):
            y, x = divmod(img[0].argmax().item(), 160)
            self.assertLess((p[:2]-torch.tensor([x,y])).norm(), 1.)
            torch.testing.assert_close(p[2:], labels[0, 0, 2:])
        with self.assertRaises(ValueError):
            perspective(image, labels, torch.ones(2))

    def test_camera_can_stay_on_host(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = BumperPyramid().to(device).eval()
        rgb = torch.zeros(1, 3, 16, 16, device=device, dtype=torch.uint8)
        scores = model.field_scores(rgb, torch.eye(3, dtype=torch.double)[None],
                                    torch.zeros(1, 2, device=device))
        self.assertEqual(scores.device, rgb.device)

    def test_field_peaks(self):
        xy = torch.tensor([[1.,1.], [1.2,1.], [1.9,1.]])
        score = torch.tensor([[[1.,3.],[2.,0.],[.1,0.]]])
        rows = peaks(score, xy)
        self.assertEqual(len(rows[0]), 2)
        self.assertEqual(rows[0][0], [1.,1.,1.,3.])
        self.assertEqual(peaks(score.fill_(-torch.inf), xy), [[]])
        with self.assertRaises(ValueError):
            peaks(score.fill_(torch.nan), xy)

    def test_point_loss_and_support(self):
        logits = torch.zeros(1, 2, 4, 5, requires_grad=True)
        points = torch.zeros(1, 6, 4)
        self.assertIsNone(point_loss(logits, points))
        points[0, 0] = torch.tensor([6., 4., 1., .7])
        loss = point_loss(logits, points)
        loss.backward()
        self.assertEqual((logits.grad[0, 1] < 0).sum().item(), 2)
        self.assertEqual(logits.grad[0, 0].abs().sum(), 0)
        points[0, 0, 0] = -1
        self.assertIsNone(point_loss(logits, points))
        model = BumperPyramid().eval()
        scores = model.field_scores(torch.zeros(1, 3, 16, 16, dtype=torch.uint8),
                                    torch.eye(3)[None], torch.tensor([[0., 0.], [20., 20.]]))
        self.assertTrue(torch.isfinite(scores[:, 0]).all())
        self.assertTrue(torch.isneginf(scores[:, 1]).all())

    def test_jitter_alignment(self):
        rgb = torch.zeros(6, 3, 40, 100, dtype=torch.uint8)
        rgb[:, :, 14, 30] = 255
        labels = torch.tensor([30., 14., 0., .8]).expand(6, 6, 4)
        images, points = jitter(rgb, labels, torch.Generator().manual_seed(5))
        for img, point in zip(images, points[:, 0]):
            y, x = divmod(img[0].argmax().item(), 100)
            self.assertLess((point[:2]-torch.tensor([x,y])).norm(), 1.)

    def test_cross_recording_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "San Diego"):
                split(root, san_diego=True)
            for key in ("2026hop_qm1", "2026hop_qm2", SAN_DIEGO):
                np.savez(root / f"{key}.npz", meta=json.dumps(dict(schema=SCHEMA, key=key, sha256=key)),
                         indices=[1], images=np.zeros((1,240,640,3), dtype=np.uint8),
                         labels=json.dumps([[[100, 120, 0, .9, 20, 10]]]))
            with self.assertRaises(ValueError):
                train(root, root / "bad", device="cpu")
            with self.assertRaises(ValueError):
                split(root, validation_keys=["2026hop_qm3"])
            training, validation = split(root, validation_keys=["2026hop_qm2"])
            self.assertEqual([p.stem for p in training], ["2026hop_qm1"])
            self.assertEqual([p.stem for p in validation], ["2026hop_qm2"])
            train(root, root / "anchor", epochs=1, holdout=1, device="cpu",
                  exchange=True, photometric=True, center=True, mixer="wide")
            anchor = BumperPyramid.restore(root / "anchor/best.pt", "cpu")
            self.assertTrue(anchor.exchange)
            with self.assertRaisesRegex(ValueError, "silhouette"):
                anchor.field_scores(None, None, None)
            with self.assertRaises(FileExistsError):
                train(root, root / "anchor", epochs=1, holdout=1, device="cpu")
            train(root, root / "run", epochs=1, holdout=1, device="cpu", san_diego=True, keystone=True)
            manifest = json.loads((root / "run/manifest.json").read_text())
            self.assertIn(SAN_DIEGO+".npz", manifest["training"])
            self.assertTrue(manifest["keystone"])
            checkpoint = torch.load(root / "run/best.pt", weights_only=True)
            BumperPyramid().load_state_dict(checkpoint["model"])
            self.assertEqual(checkpoint["row"]["validation_frames"], 1)
            train(root, root / "fine", epochs=1, holdout=1, device="cpu", stride=2, context=True,
                  keystone=True, lens=True)
            restored = BumperPyramid.restore(root / "fine/best.pt", "cpu")
            self.assertEqual(restored.stride, 2)
            self.assertIsNotNone(restored.context)
            for enabled, count in ((False, 1), (True, -1), (True, 25)):
                with self.assertRaisesRegex(ValueError, "mixing"):
                    train(root, root / "invalid", device="cpu", san_diego=enabled,
                          san_diego_per_batch=count)
            train(root, root / "blend", epochs=1, holdout=1, device="cpu",
                  san_diego=True, san_diego_per_batch=2)
            manifest = json.loads((root / "blend/manifest.json").read_text())
            self.assertIn(SAN_DIEGO+".npz", manifest["training"])
            self.assertEqual(manifest["san_diego_per_batch"], 2)
            row = torch.load(root / "blend/best.pt", weights_only=True)["row"]
            self.assertEqual((row["train_frames"], row["validation_frames"]), (3, 1))
