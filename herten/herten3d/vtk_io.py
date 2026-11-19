"""Read and write legacy ASCII VTK STRUCTURED_POINTS files as [x, y, z] arrays."""

import hashlib
from pathlib import Path

import numpy as np

HEADER_KEYS = ("DATASET", "DIMENSIONS", "ORIGIN", "SPACING", "POINT_DATA", "CELL_DATA", "SCALARS")


def sha256(path, chunk=1 << 24):
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_vtk(path):
    """Read a legacy ASCII STRUCTURED_POINTS file.

    Returns ``(array, meta)`` with ``array`` indexed ``[x, y, z]``. The file
    stores values x fastest, then y, then z (VTK convention, confirmed by the
    PANGAEA README and by tests/test_vtk_io.py).
    """
    raw = Path(path).read_bytes()
    lines = raw.split(b"\n", 12)
    meta = {"title": lines[1].decode().strip(), "encoding": lines[2].decode().strip()}
    n_header = None
    for i, line in enumerate(lines[:12]):
        text = line.decode().strip()
        key = text.split(" ", 1)[0]
        if key in HEADER_KEYS:
            meta[key] = text.split()[1:]
        if key == "LOOKUP_TABLE":
            n_header = i + 1
            break
    if n_header is None or meta["encoding"] != "ASCII":
        raise ValueError(f"{path}: not an ASCII legacy VTK file with LOOKUP_TABLE")
    if meta.get("DATASET") != ["STRUCTURED_POINTS"]:
        raise ValueError(f"{path}: unsupported dataset {meta.get('DATASET')}")
    if "POINT_DATA" not in meta:
        raise ValueError(f"{path}: only POINT_DATA is supported")
    dims = tuple(int(v) for v in meta["DIMENSIONS"])
    n_values = int(meta["POINT_DATA"][0])
    if n_values != int(np.prod(dims)):
        raise ValueError(f"{path}: POINT_DATA {n_values} != prod(DIMENSIONS) {dims}")
    body = b"\n".join(raw.split(b"\n", n_header)[n_header:])
    flat = np.array(body.split(), dtype=np.int64)
    if flat.size != n_values:
        raise ValueError(f"{path}: read {flat.size} values, header says {n_values}")
    info = {
        "path": str(path),
        "title": meta["title"],
        "dataset": "STRUCTURED_POINTS",
        "association": "POINT_DATA",
        "dimensions_xyz": list(dims),
        "origin_m": [float(v) for v in meta["ORIGIN"]],
        "spacing_m": [float(v) for v in meta["SPACING"]],
        "scalars": meta.get("SCALARS"),
        "n_values": n_values,
    }
    return flat.reshape(dims, order="F"), info


def write_vtk(path, array, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0), name="facies"):
    """Write an [x, y, z] integer array as a legacy ASCII STRUCTURED_POINTS file."""
    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError("array must be 3D [x, y, z]")
    nx, ny, nz = array.shape
    header = (
        "# vtk DataFile Version 3.0\nherten3d\nASCII\nDATASET STRUCTURED_POINTS\n"
        f"DIMENSIONS {nx} {ny} {nz}\nORIGIN {' '.join(map(str, origin))}\n"
        f"SPACING {' '.join(map(str, spacing))}\nPOINT_DATA {array.size}\n"
        f"SCALARS {name} int 1\nLOOKUP_TABLE default\n"
    )
    with open(path, "w") as fh:
        fh.write(header)
        np.savetxt(fh, array.ravel(order="F"), fmt="%d")
