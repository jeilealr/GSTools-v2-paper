import numpy as np

from herten3d import diagnostics as d


def test_proportions_absent_class():
    a = np.zeros((4, 4, 4), dtype=np.int8)
    p = d.proportions(a, 3)
    assert p.tolist() == [1.0, 0.0, 0.0]


def test_connectivity_two_blobs():
    a = np.zeros((6, 6, 6), dtype=np.int8)
    a[0:2, 0:2, 0:2] = 1  # 8 cells
    a[4:6, 4:6, 4:6] = 1  # 8 cells, diagonal separation -> separate for 6- and 26-adjacency
    c = d.connectivity(a, 2)[1]
    assert c["n_components"] == 2
    assert np.isclose(c["intrinsic"], (64 + 64) / 16**2)
    assert np.isclose(c["total"], 128 / 216**2)
    assert c["largest_fraction"] == 0.5
    assert c["spans"] == [False, False, False]
    assert np.isnan(d.connectivity(a, 3)[2]["intrinsic"])


def test_diagonal_adjacency_differs():
    a = np.zeros((2, 2, 1), dtype=np.int8)
    a[0, 0, 0] = a[1, 1, 0] = 1
    assert d.connectivity(a, 2, adjacency=6)[1]["n_components"] == 2
    assert d.connectivity(a, 2, adjacency=26)[1]["n_components"] == 1


def test_spanning_layer():
    a = np.zeros((5, 5, 5), dtype=np.int8)
    a[:, :, 2] = 1
    c = d.connectivity(a, 2)[1]
    assert c["spans"] == [True, True, False]


def test_one_cell_axis_and_constant():
    a = np.ones((3, 1, 4), dtype=np.int8)
    s = d.summarize(a, n_classes=2)
    assert s["proportions"] == [0.0, 1.0]
    assert s["intrinsic_connectivity"][1] == 1.0
    cmp = d.compare(s, s)
    assert cmp["tv_proportions"] == 0.0 and cmp["intrinsic_conn_error"] == 0.0
