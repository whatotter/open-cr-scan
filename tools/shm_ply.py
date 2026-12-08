"""Binary PLY from scan_live point records (viewer stream -> CAD file).

Positions are float32 millimetres (the shm stream carries metres), plus RGB and
the 0..255 quality byte that the bridge stores in `q`.
"""

from __future__ import annotations

import numpy as np

RECORD = np.dtype([
    ("pos", "<f4", (3,)),
    ("col", "u1", (4,)),
])
HEADER = """ply
format binary_little_endian 1.0
comment bambu-creality scan bridge (fused, host-side)
comment units millimetres
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar quality
end_header
"""


def build(points, scale: float = 1000.0) -> bytes:
    n = len(points)
    if n == 0:
        raise ValueError("empty cloud")

    rec = np.empty(n, dtype=RECORD)
    rec["pos"][:, 0] = points["x"] * scale
    rec["pos"][:, 1] = points["y"] * scale
    rec["pos"][:, 2] = points["z"] * scale
    rec["col"][:, 0] = points["r"]
    rec["col"][:, 1] = points["g"]
    rec["col"][:, 2] = points["b"]
    rec["col"][:, 3] = points["q"]

    return HEADER.format(n=n).encode("ascii") + rec.tobytes()
