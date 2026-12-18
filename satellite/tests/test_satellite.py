r"""
Tests of the satellite method
-----------------------------

Synthetic arrays only: the log-linear trend, the contrast, the window tiling,
the RDN layers and checkpoint loader, and the metrics.
"""

import os
import pickle
import sys
import unittest
import zipfile

import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
)

import evaluate  # noqa: E402
import method  # noqa: E402
import rdn  # noqa: E402


class TestTrend(unittest.TestCase):
    def test_recovers_log_linear_trend(self):
        rng = np.random.default_rng(1)
        ti_ls = rng.uniform(0.05, 0.5, (4, 160, 160))
        tg_ls = rng.uniform(0.05, 0.5, (4, 40, 40))
        X_ti, X_tg = method.design(ti_ls), method.design(tg_ls)
        w = rng.normal(0.0, 0.1, (4, 5))  # w[i]: weights of file band i
        ti_s2 = np.stack(
            [
                np.kron(np.exp(X_ti @ w[i]).reshape(160, 160), np.ones((3, 3)))
                for i in range(4)
            ]
        )
        c_ti, c_tg = method.trend(ti_s2, ti_ls, tg_ls)
        for i in range(4):
            np.testing.assert_allclose(c_ti[i].ravel(), X_ti @ w[i], atol=1e-8)
            np.testing.assert_allclose(c_tg[i].ravel(), X_tg @ w[i], atol=1e-8)


class TestContrast(unittest.TestCase):
    def test_zero_on_constant_field(self):
        c = np.full((4, 40, 40), 0.7)
        np.testing.assert_allclose(method.contrast(c), 0.0, atol=1e-12)


class TestWindows(unittest.TestCase):
    def test_windows_cover_tile_once(self):
        fine_cover = np.zeros((480, 480), dtype=int)
        ls_cover = np.zeros((160, 160), dtype=int)
        for j in range(16):
            ls, fine = method.window(j)
            fine_cover[fine] += 1
            ls_cover[ls] += 1
        self.assertTrue((fine_cover == 1).all())
        self.assertTrue((ls_cover == 1).all())


class TestRDN(unittest.TestCase):
    def test_pixel_shuffle_matches_torch_layout(self):
        # torch.nn.PixelShuffle: out[c, h r + i, w r + j] = in[c r^2 + i r + j, h, w]
        r, C, H, W = 3, 2, 4, 5
        x = np.arange(C * r * r * H * W, dtype=np.float32).reshape(
            C * r * r, H, W
        )
        y = rdn.pixel_shuffle(x, r)
        self.assertEqual(y.shape, (C, H * r, W * r))
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    for i in range(r):
                        for j in range(r):
                            self.assertEqual(
                                y[c, h * r + i, w * r + j],
                                x[c * r * r + i * r + j, h, w],
                            )

    def test_ckpt_loader_rejects_unknown_global(self):
        class Evil:
            def __reduce__(self):
                return (os.getcwd, ())

        path = os.path.join(os.path.dirname(__file__), "_evil.pth")
        try:
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("arch/data.pkl", pickle.dumps(Evil()))
            with self.assertRaises(pickle.UnpicklingError):
                rdn.load_checkpoint(path)
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.t = np.random.default_rng(2).uniform(0.05, 0.5, (4, 48, 48))

    def test_vario_ratio_one_on_identity(self):
        scores, curve = evaluate.score(self.t, self.t)
        self.assertAlmostEqual(scores["var1020"], 1.0, places=12)
        np.testing.assert_allclose(curve, 0.0, atol=1e-12)

    def test_ndvi_rmse_masks_nonfinite(self):
        e = self.t.copy()
        e[2, 0, 0] = e[3, 0, 0] = 0.0  # NDVI is 0 / 0 here
        t = self.t.copy()
        t[3, 1, 1] += 0.1
        with np.errstate(invalid="ignore", divide="ignore"):
            r = evaluate.ndvi_rmse(e, t)
        self.assertTrue(np.isfinite(r))
        e2, t2 = e.copy(), t.copy()
        e2[:, 0, 0] = t2[:, 0, 0] = 0.3
        self.assertAlmostEqual(r, evaluate.ndvi_rmse(e2, t2), places=3)


if __name__ == "__main__":
    unittest.main()
