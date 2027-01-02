import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import numpy as np
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    from synoptic.sft_pretrain import train, SCHEMA
    from synoptic.sft_registration import project_batch
    from synoptic.sft_backbone import BumperPyramid
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch and transformers")
class FoundationTests(unittest.TestCase):
    def test_local_training_and_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "weights"
            cfg = Dinov2WithRegistersConfig(hidden_size=24, num_attention_heads=3,
                                            num_hidden_layers=3, image_size=56, patch_size=14)
            encoder = Dinov2WithRegistersModel(cfg)
            encoder.save_pretrained(source)
            for key in ("2026hop_qm1", "2026hop_qm2"):
                np.savez(root / f"{key}.npz", meta=json.dumps(dict(schema=SCHEMA, key=key, sha256=key)),
                         indices=[1], images=np.zeros((1,240,640,3), dtype=np.uint8),
                         labels=json.dumps([[[100, 120, 0, .9, 20, 10]]]))
            opts = dict(epochs=1, holdout=1, device="cpu", dino=source, exchange=True,
                        dino_layers=[1, 2])
            for invalid in ([0], [1, 1], [3]):
                with self.assertRaisesRegex(ValueError, "intermediate DINO"):
                    train(root, root / "run", **dict(opts, dino_layers=invalid))
            with self.assertRaisesRegex(ValueError, "requires --dino"):
                train(root, root / "run", **dict(opts, dino=None))
            train(root, root / "run", **opts)
            restored = BumperPyramid.restore(root / "run/best.pt", "cpu")
            self.assertEqual(restored.patches.layers, (1, 2))
            self.assertEqual(restored.patches.adapter[0].in_channels, 72)
            torch.testing.assert_close(encoder.state_dict(), restored.patches.encoder.state_dict())
            images = torch.zeros(1, 3, 240, 640, dtype=torch.uint8)
            pixels = {"box10": torch.tensor([[[40., 30.]]])}
            result = project_batch([restored], images, pixels)
            self.assertTrue(result["box10"].isfinite().all())
            with self.assertRaises(FileExistsError):
                train(root, root / "run", **opts)
            (source / "config.json").write_text('{"model_type":"dinov2"}')
            with self.assertRaisesRegex(ValueError, "with registers"):
                train(root, root / "bad", **opts)
            self.assertFalse((root / "bad").exists())

    def test_frozen_odd_rectangle_and_offline_restore(self):
        config = Dinov2WithRegistersConfig(hidden_size=24, num_attention_heads=3,
                                           num_hidden_layers=1, image_size=56, patch_size=14)
        arch = dict(dino_config=config.to_dict())
        model = BumperPyramid(**arch).train()
        images = torch.randint(256, (2, 3, 47, 79), dtype=torch.uint8)
        logits = model(images)
        self.assertEqual(logits.shape, (2, 2, 12, 20))
        logits.square().mean().backward()
        self.assertFalse(model.patches.encoder.training)
        self.assertTrue(all(p.grad is None for p in model.patches.encoder.parameters()))
        self.assertGreater(model.patches.adapter[0].weight.grad.abs().sum(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            torch.save(dict(architecture=arch, model=model.state_dict()), path)
            restored = BumperPyramid.restore(path, "cpu")
            torch.testing.assert_close(model.eval()(images), restored(images))
            # Optional layer selection can be serialized as null or an empty list.
            for layers in (None, []):
                architecture = dict(arch, dino_layers=layers, guided=False, exchange=False, stride=4)
                torch.save(dict(architecture=architecture, model=model.state_dict()), path)
                for _ in range(2):
                    restored = BumperPyramid.restore(path, "cpu")
                    self.assertEqual(restored.patches.layers, ())
                    torch.testing.assert_close(model(images), restored(images))
            torch.save(dict(architecture=dict(arch, dino_layers=[1]), model=model.state_dict()), path)
            with self.assertRaisesRegex(ValueError, "intermediate DINO"):
                BumperPyramid.restore(path, "cpu")
