import numpy as np

from herten3d.vtk_io import read_vtk, write_vtk


def test_roundtrip_asymmetric(tmp_path):
    x, y, z = np.meshgrid(np.arange(4), np.arange(3), np.arange(2), indexing="ij")
    a = x + 10 * y + 100 * z
    write_vtk(tmp_path / "a.vtk", a, spacing=(0.05, 0.05, 0.05))
    b, info = read_vtk(tmp_path / "a.vtk")
    assert b.shape == (4, 3, 2)
    assert info["dimensions_xyz"] == [4, 3, 2]
    np.testing.assert_array_equal(a, b)
    assert b[1, 0, 0] == 1 and b[0, 1, 0] == 10 and b[0, 0, 1] == 100


def test_file_order_is_x_fastest(tmp_path):
    x, y, z = np.meshgrid(np.arange(4), np.arange(3), np.arange(2), indexing="ij")
    write_vtk(tmp_path / "a.vtk", x + 10 * y + 100 * z)
    values = [int(v) for v in (tmp_path / "a.vtk").read_text().split("LOOKUP_TABLE default\n")[1].split()]
    assert values[:5] == [0, 1, 2, 3, 10]
    assert values[12] == 100
