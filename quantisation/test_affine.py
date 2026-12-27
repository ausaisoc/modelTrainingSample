"""Local codec checks. The synthetic tests do not download any model."""

import unittest

import numpy as np
import torch

from affine import unpack

try:
    import mlx.core as mx
except ImportError:
    mx = None


class Portable(unittest.TestCase):
    def test_word_order(self):
        words = torch.from_numpy(np.array([[0x76543210] * 4], dtype=np.uint32))
        scale = torch.tensor([[0.25]], dtype=torch.float16)
        bias = torch.tensor([[-0.5]], dtype=torch.float16)
        actual = unpack(words, scale, bias, 4, 32, (1, 32))
        target = (torch.arange(8).repeat(4) * 0.25 - 0.5).reshape(1, 32)
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


@unittest.skipIf(mx is None, "MLX is required for calibration tests")
class AffineTests(unittest.TestCase):
    def test_group_error_and_storage(self):
        from fit_affine import fit_group

        rng = np.random.default_rng(42)
        for bits, group in ((4, 64), (8, 64), (4, 32)):
            x = rng.normal(0, 0.08, (2, 8, 128)).astype(np.float32)
            x[:, 0, :] = 0
            weight = rng.lognormal(0, 1, (2, 128)).astype(np.float32)
            costs = []
            for tune in (False, True):
                q, s, b = fit_group(mx.array(x), mx.array(weight), bits, group, tune)
                restored = unpack(
                    *(torch.from_numpy(np.array(a)) for a in (q, s, b)),
                    bits,
                    group,
                    x.shape,
                )
                native = mx.dequantize(
                    q,
                    s.astype(mx.float32),
                    b.astype(mx.float32),
                    group_size=group,
                    bits=bits,
                )
                np.testing.assert_array_equal(restored.numpy(), np.array(native))
                costs.append(
                    (((x - restored.numpy()) ** 2) * weight[:, None])
                    .reshape(-1, group)
                    .sum(-1)
                )
            self.assertTrue((costs[1] <= costs[0] + 1e-8).all())
            self.assertLess(costs[1].sum(), costs[0].sum())


if __name__ == "__main__":
    unittest.main()
