import unittest

from synoptic.sft_geometry import project_views

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class ProjectViewsTests(unittest.TestCase):
    def test_integer_maps_preserve_fractional_samples_and_supported_zero(self):
        features = torch.tensor([0, 1]).reshape(1, 1, 1, 1, 1, 2)
        matrices = torch.eye(3).reshape(1, 1, 1, 3, 3)
        xy = torch.tensor([[0., 0.], [.5, 0.], [1.1, 0.]])
        tokens, support = project_views(features, matrices, torch.tensor([[[True]]]), xy)
        torch.testing.assert_close(tokens.flatten(), torch.tensor([0., .5, 0.]))
        self.assertEqual(support.flatten().tolist(), [True, True, False])

    def test_bilinear_fusion_and_per_frame_visibility(self):
        ramp = torch.tensor([[0., 2., 4.], [4., 6., 8.]])
        views = torch.stack([ramp, ramp + 10])
        features = torch.stack([views, views + 20], 1).repeat(1, 2, 1, 1, 1, 1)
        matrices = torch.eye(3).repeat(1, 2, 2, 1, 1)
        matrices[:, :, 1, 0, 2] = 1
        valid = torch.tensor([[[True, True], [False, True]]])
        xy = torch.tensor([[.5, .5], [2., 1.], [-1., 0.], [0., 1.1]])
        tokens, support = project_views(features, matrices, valid, xy)
        torch.testing.assert_close(tokens, torch.tensor([[
            [[9., 29.], [8., 28.], [10., 30.], [0., 0.]],
            [[15., 35.], [0., 0.], [10., 30.], [0., 0.]],
        ]]))
        torch.testing.assert_close(support, torch.tensor([[
            [True, True, True, False], [True, False, True, False],
        ]]))

    def test_perspective_and_undefined_points(self):
        features = torch.tensor([2., 6.]).reshape(1, 1, 1, 1, 1, 2)
        matrices = torch.eye(3).reshape(1, 1, 1, 3, 3)
        matrices[..., 2, 0] = 1
        xy = torch.tensor([[1., 0.], [-1., 0.], [torch.nan, 0.]])
        tokens, support = project_views(features, matrices, torch.tensor([[[True]]]), xy)
        torch.testing.assert_close(tokens.flatten(), torch.tensor([4., 0., 0.]))
        self.assertEqual(support.flatten().tolist(), [True, False, False])

    def test_nonfinite_views_and_missing_batch(self):
        features = torch.tensor([3., torch.nan, 9.]).reshape(1, 1, 3, 1, 1, 1)
        matrices = torch.eye(3).repeat(2, 1, 3, 1, 1)
        matrices[:, :, 2, 2, 2] = torch.inf
        valid = torch.tensor([[[True, True, True]], [[False, True, True]]])
        tokens, support = project_views(features.expand(2, -1, -1, -1, -1, -1),
                                        matrices, valid, torch.zeros(1, 2))
        torch.testing.assert_close(tokens.flatten(), torch.tensor([3., 0.]))
        self.assertEqual(support.flatten().tolist(), [True, False])
