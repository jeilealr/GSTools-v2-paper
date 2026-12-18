r"""
Tests of the gap-fill data functions
------------------------------------

Synthetic zips only: the parser, the Magnus dewpoint and the CLOUD rule.
"""

import os
import sys
import tempfile
import unittest
import zipfile

import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
)

import data  # noqa: E402


def make_zip(folder, name, member, text):
    """Write a zip `name` with one member `member` holding `text` into `folder`."""
    path = os.path.join(folder, name)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(member, text)
    return path


class TestData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_magnus_roundtrip(self):
        T = np.linspace(-20, 35, 56)[:, None]
        RH = np.linspace(5, 100, 96)[None, :]
        Td = data.dewpoint(T, RH)
        RH_back = data.rh_from_dewpoint(T, Td)
        np.testing.assert_allclose(
            RH_back, np.broadcast_to(RH, RH_back.shape), atol=1e-9
        )

    def test_dewpoint_le_T(self):
        T = np.linspace(-20, 35, 56)[:, None]
        RH = np.linspace(1, 100, 100)[None, :]
        self.assertTrue(np.all(data.dewpoint(T, RH) <= T + 1e-12))

    def test_parse_column(self):
        text = (
            "STATIONS_ID;MESS_DATUM;QN_8;TT_TU;RF_TU;eor\n"
            "1;2003123123;3;9.9;80;eor\n"  # before the grid, dropped
            "1;2004010100;3;1.5;80;eor\n"
            "1;2004010101;3;-999;80;eor\n"  # -999 becomes NaN
            "1;2004010103;3;4.0;80;eor\n"  # hour 2 is absent, becomes NaN
        )
        path = make_zip(
            self.tmp.name,
            "stundenwerte_TU_00001_test_hist.zip",
            "produkt_tu_stunde_test.txt",
            text,
        )
        out = data.parse_column(path, "TT_TU", data.START, 4)
        np.testing.assert_array_equal(out[[0, 3]], [1.5, 4.0])
        self.assertTrue(np.isnan(out[[1, 2]]).all())

    def test_parse_column_duplicate_hour_raises(self):
        text = (
            "STATIONS_ID;MESS_DATUM;QN_8;TT_TU;eor\n"
            "1;2004010100;3;1.0;eor\n"
            "1;2004010100;3;2.0;eor\n"
        )
        path = make_zip(
            self.tmp.name,
            "stundenwerte_TU_00001_test_hist.zip",
            "produkt_tu_stunde_test.txt",
            text,
        )
        with self.assertRaises(ValueError):
            data.parse_column(path, "TT_TU", data.START, 4)

    def test_cloud_minus_one_is_nan(self):
        text = (
            "STATIONS_ID;MESS_DATUM;QN_8;V_N;eor\n"
            "1;2004010100;3;-1;eor\n"
            "1;2004010101;3;5;eor\n"
        )
        make_zip(
            self.tmp.name,
            "stundenwerte_N_00001_test_hist.zip",
            "produkt_n_stunde_test.txt",
            text,
        )
        X, sids = data.read_pools(self.tmp.name, ["CLOUD"], n_hours=3)["CLOUD"]
        self.assertEqual(X.dtype, np.float32)
        np.testing.assert_array_equal(sids, [1])
        self.assertEqual(X[1, 0], 5.0)
        self.assertTrue(np.isnan(X[0, 0]) and np.isnan(X[2, 0]))


if __name__ == "__main__":
    unittest.main()


import method  # noqa: E402
import run  # noqa: E402

N_TRAIN_SYN = 2000
EVENT_SYN = dict(eid=0, idx=0, sid=1, start=2100, length=12)


def synthetic_pools(H=2400, n_st=8, seed=5):
    """Six pools of `n_st` stations (sids 1..n_st) with a shared weather signal, and station coordinates."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 1, (H, 1))
    t = np.arange(H)[:, None]

    def noise(scale):
        return rng.normal(0, scale, (H, n_st))

    pools = {
        "T": 10 + 5 * np.sin(2 * np.pi * t / 24) + 2 * common + noise(0.5),
        "RH": np.clip(70 - 10 * common + noise(3), 20, 100),
        "P": np.maximum(0, noise(1)) * (rng.random((H, n_st)) < 0.2),
        "PRES": 1010 + common + noise(0.5),
        "WIND": np.abs(3 + noise(1)),
        "CLOUD": np.clip(np.round(4 + 2 * common + noise(1)), 0, 8),
    }
    sids = np.arange(1, n_st + 1)
    pools = {v: (X.astype(np.float32), sids) for v, X in pools.items()}
    coords = {int(s): (48 + 0.1 * s, 8 + 0.2 * s) for s in sids}
    return pools, coords


class TestMethod(unittest.TestCase):
    def test_regression_recovers_beta(self):
        rng = np.random.default_rng(1)
        n = 35040
        t = np.arange(n)
        seas = 3 * np.sin(
            2 * np.pi * t / 24
        )  # constant within a month x hour cell
        common = rng.normal(0, 1, n)
        X_nb = (
            seas[:, None] + common[:, None] + 0.01 * rng.normal(0, 1, (n, 4))
        )
        own = seas + 0.7 * common + 0.01 * rng.normal(0, 1, n)
        fit, clim, beta = method.regression(own, X_nb, n)
        self.assertLess(abs(beta - 0.7), 0.01)
        self.assertEqual(fit.shape, (n,))

    def test_baseline_meets_edges_linear(self):
        pools, coords = synthetic_pools()
        pools = method.with_dewpoint(pools)
        out = method.baseline(EVENT_SYN, pools, coords, n_train=N_TRAIN_SYN)
        s, L = EVENT_SYN["start"], EVENT_SYN["length"]
        v = method._view(EVENT_SYN, pools, coords)
        fit, _, _ = method.regression(
            v["own"]["T"], v["nbx"]["T"], N_TRAIN_SYN
        )
        res = v["own"]["T"] - fit
        rl, rr = res[s - 1], res[s + L]
        frac = np.arange(1, L + 1) / (L + 1)
        self.assertEqual(out.shape, (L, 6))
        np.testing.assert_allclose(
            out[:, 0] - fit[s : s + L], rl + (rr - rl) * frac, atol=1e-9
        )

    def test_rank_roundtrip(self):
        x = np.array([3.0, 1.0, 2.0, np.nan, 2.0, 5.0])
        u, mid = method.rank_table(x)
        r = method.to_rank(x, u, mid)
        ok = ~np.isnan(x)
        np.testing.assert_array_equal(method.from_rank(r[ok], u, mid), x[ok])
        self.assertTrue(np.isnan(r[3]))

    def test_neighbours_raises_below_kmin(self):
        X = np.ones(
            (10, 4), dtype=np.float32
        )  # three candidates besides sid 1
        sids = np.array([1, 2, 3, 4])
        coords = {
            1: (50.0, 10.0),
            2: (50.1, 10.0),
            3: (50.2, 10.0),
            4: (50.3, 10.0),
        }
        with self.assertRaises(ValueError):
            method.neighbours((X, sids), 1, np.arange(10), coords)

    def test_fill_values_from_training(self):
        pools, coords = synthetic_pools()
        pools = method.with_dewpoint(pools)
        out = method.fill(
            EVENT_SYN, pools, coords, seed=7, n_train=N_TRAIN_SYN
        )
        self.assertEqual(out.shape, (10, EVENT_SYN["length"], 6))
        self.assertTrue(np.isfinite(out).all())
        for j, v in ((2, "P"), (5, "CLOUD")):
            train = pools[v][0][:N_TRAIN_SYN, 0]
            self.assertTrue(np.isin(out[..., j], train).all(), v)


class TestScores(unittest.TestCase):
    def test_coverage_calibrated(self):
        # Exchangeable members and truth: (M - 1) / (M + 1) = 81.8 % of hours.
        rng = np.random.default_rng(3)
        members = [rng.normal(size=(10, 24, 6)) for _ in range(400)]
        truths = [rng.normal(size=(24, 6)) for _ in range(400)]
        cov = run.coverage(members, truths)
        np.testing.assert_allclose(cov, 100 * 9 / 11, atol=1.5)

    def test_shuffle_keeps_member_values(self):
        rng = np.random.default_rng(4)
        members = [rng.normal(size=(10, 24, 6))]
        out = run.shuffled(members)[0]
        for j in range(6):
            np.testing.assert_array_equal(
                np.sort(out[..., j], axis=0),
                np.sort(members[0][..., j], axis=0),
            )
        self.assertFalse(np.array_equal(out, members[0]))

    def test_bootstrap_interval_contains_value(self):
        rng = np.random.default_rng(5)
        per_gap = rng.uniform(1, 2, size=(30, 2, 6))
        res = run.boot(per_gap, run.ratio)
        self.assertTrue(np.all(res["lo"] <= res["value"]))
        self.assertTrue(np.all(res["value"] <= res["hi"]))
