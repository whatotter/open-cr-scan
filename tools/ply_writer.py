"""PTS2 -> PLY writer for the live scanner bridge.

The Frida agent (analysis/frida/dual_agent.js) sends point buffers to
frida_host.py, which frames them as:

    source u8 | flags u8 | pad u16 | count u32 | positions | attributes

`flags & 3` selects the attribute channel:

    0  no attributes
    1  one uchar per point (quality / confidence, 0..255)
    2  three uchar per point (RGB, 0..255)
    3  no attributes, points are in capture order (recency ramp)

`flags & 4` means positions are int16 millimetres; otherwise float32 metres.
PLY output is always in millimetres (the float path is scaled by 1000), which
is what CAD and inspection tools expect.

PLY is written as binary little-endian.  Quantised positions are copied
verbatim as `short`, so no per-point Python loop is needed even for 100k+
points; the float path does a single vectorised scale.

This module is deliberately dependency-free so it can be unit-tested on a
machine without aiortc / websockets installed.
"""

from __future__ import annotations

import array
import math
import os
import struct
import sys
import time

HEADER = struct.Struct("<BBHI")

PLY_MAGIC = b"ply\n"
FUSED = 1


def parse_message(body: bytes):
    """Split a relay frame into (source, flags, count, payload)."""
    if len(body) < HEADER.size:
        raise ValueError("short PTS2 frame")
    source, flags, _pad, count = HEADER.unpack_from(body, 0)
    return source, flags, count, body[HEADER.size:]


def describe(flags: int) -> str:
    quant = bool(flags & 4)
    mode = flags & 3
    attrs = {0: "none", 1: "quality", 2: "rgb", 3: "recency"}[mode]
    unit = "int16 mm" if quant else "float32 m"
    return f"in={unit} out=mm attributes={attrs}"


def build_ply(source: int, flags: int, count: int, payload: bytes) -> bytes:
    """Build a complete binary PLY file from one PTS2 payload."""
    if count < 0:
        raise ValueError("negative point count")

    quant = bool(flags & 4)
    mode = flags & 3
    pos_size = 6 if quant else 12
    attr_size = 3 if mode == 2 else (1 if mode == 1 else 0)
    stride = pos_size + attr_size
    if stride == 0:
        raise ValueError("no point data")

    have = len(payload) // stride
    count = min(count, have)
    if count <= 0:
        raise ValueError("empty point cloud")

    need = count * stride
    payload = payload[:need]
    positions = payload[: count * pos_size]
    attrs = payload[count * pos_size:]

    lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment bambu-creality live scan bridge",
        f"comment source {'fused' if source == FUSED else 'frame'}",
        "comment units millimetres",
        f"comment attributes {('none', 'quality', 'rgb', 'recency')[mode]}",
        f"element vertex {count}",
        "property short x" if quant else "property float x",
        "property short y" if quant else "property float y",
        "property short z" if quant else "property float z",
    ]
    if mode == 2:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    elif mode == 1:
        lines.append("property uchar quality")
    lines.append("end_header")

    head = ("\n".join(lines) + "\n").encode("ascii")

    if quant:
        if sys.byteorder == "little":
            pos_out = positions
        else:
            a = array.array("h", positions)
            a.byteswap()
            pos_out = a.tobytes()
    else:
        # engine sends metres as float32; PLY consumers want millimetres
        a = array.array("f", positions)
        if sys.byteorder != "little":
            a.byteswap()
        b = array.array("f", (v * 1000.0 for v in a))
        if sys.byteorder != "little":
            b.byteswap()
        pos_out = b.tobytes()

    return head + pos_out + attrs


def write_atomic(path: str, blob: bytes) -> None:
    """Write via a temporary file so readers never see a half-written PLY."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(blob)
    os.replace(tmp, path)


def write_message(path: str, body: bytes) -> int:
    """Convenience wrapper: PTS2 frame body -> PLY file.  Returns point count."""
    source, flags, count, payload = parse_message(body)
    pos_size = 6 if flags & 4 else 12
    mode = flags & 3
    stride = pos_size + (3 if mode == 2 else (1 if mode == 1 else 0))
    points = min(count, len(payload) // stride) if stride else 0
    blob = build_ply(source, flags, count, payload)
    write_atomic(path, blob)
    return points


def snapshot_path(folder: str, prefix: str = "scan") -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = os.path.join(folder, f"{prefix}_{stamp}.ply")
    n = 1
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{prefix}_{stamp}_{n}.ply")
        n += 1
    return candidate


def _demo() -> None:
    """Generate a helix with per-point quality so the file can be checked."""
    count = 20000
    payload = bytearray()
    for i in range(count):
        t = i / count * 24 * 3.141592653589793
        x = int(120 * math.cos(t))
        y = int(20 + 80 * t / (24 * math.pi))
        z = int(120 * math.sin(t))
        payload += struct.pack("<hhh", x, y, z)
        payload.append(int(255 * i / count))
    out = build_ply(FUSED, 5, count, bytes(payload))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio", "demo.ply")
    write_atomic(path, out)
    print(f"wrote {path} ({len(out)} bytes, {count} points, {describe(5)})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        _demo()
    else:
        print(__doc__)
