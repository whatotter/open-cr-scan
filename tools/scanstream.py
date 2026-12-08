"""Shared-memory protocol between scanhost and the Blender monitor.

One mapping, three rotating slots.  The producer writes a slot, then publishes
its sequence number; the consumer reads the newest complete slot and copies it
out.  If the producer laps the consumer, the consumer simply misses a frame.

Layout (little-endian):

    offset  size  field
    0       4     magic 0x534C5631 ("SLV1")
    4       2     version
    6       2     header_size (512)
    8       2     slot_count (3)
    10      2     point_stride (16)
    12      4     max_points
    16      4     flags
    20      4     reserved
    24      8     latest_seq
    32      8     write_ns
    40      24    reserved
    64      128*3 slot metadata
    512     ...   slot data (3 * max_points * 16 bytes)

Point record (16 bytes):
    float32 x, y, z   metres, Blender space (Z-up)
    uint8   r, g, b   display colour
    uint8   q         quality / confidence (0..255)

Slot metadata (128 bytes):
    uint64 seq
    uint64 timestamp_ns
    uint32 point_count
    uint32 flags
    float32 min[3]
    float32 max[3]
    float32 pose[16]
    (16 bytes padding)

This module is deliberately tiny and dependency-free apart from numpy, so the
same layout can be reimplemented in C++ with CreateFileMapping.
"""

from __future__ import annotations

import struct
import time

import numpy as np

MAGIC = 0x534C5631
VERSION = 1
HEADER_SIZE = 512
SLOT_COUNT = 3
POINT_STRIDE = 16
SLOT_META_OFFSET = 64
SLOT_META_SIZE = 128
DATA_OFFSET = 512
DEFAULT_MAX_POINTS = 400_000
SHM_NAME = "scan_live_v1"

OFF_MAGIC = 0
OFF_VERSION = 4
OFF_HEADER_SIZE = 6
OFF_SLOT_COUNT = 8
OFF_POINT_STRIDE = 10
OFF_MAX_POINTS = 12
OFF_FLAGS = 16
OFF_LATEST_SEQ = 24
OFF_WRITE_NS = 32

SLOT_META_FMT = "<QQII3f3f16f"   # 112 bytes

POINT_DTYPE = np.dtype({
    "names": ["x", "y", "z", "r", "g", "b", "q"],
    "formats": ["<f4", "<f4", "<f4", "u1", "u1", "u1", "u1"],
    "offsets": [0, 4, 8, 12, 13, 14, 15],
    "itemsize": POINT_STRIDE,
})


def mapping_size(max_points: int = DEFAULT_MAX_POINTS) -> int:
    return DATA_OFFSET + SLOT_COUNT * max_points * POINT_STRIDE


def slot_bytes(max_points: int) -> int:
    return max_points * POINT_STRIDE


def init_mapping(buf, max_points: int = DEFAULT_MAX_POINTS) -> None:
    buf[:] = b"\x00" * len(buf)
    struct.pack_into("<I", buf, OFF_MAGIC, MAGIC)
    struct.pack_into("<H", buf, OFF_VERSION, VERSION)
    struct.pack_into("<H", buf, OFF_HEADER_SIZE, HEADER_SIZE)
    struct.pack_into("<H", buf, OFF_SLOT_COUNT, SLOT_COUNT)
    struct.pack_into("<H", buf, OFF_POINT_STRIDE, POINT_STRIDE)
    struct.pack_into("<I", buf, OFF_MAX_POINTS, max_points)
    struct.pack_into("<I", buf, OFF_FLAGS, 0)
    struct.pack_into("<Q", buf, OFF_LATEST_SEQ, 0)
    struct.pack_into("<Q", buf, OFF_WRITE_NS, 0)


def header(buf) -> dict:
    magic, = struct.unpack_from("<I", buf, OFF_MAGIC)
    version, header_size, slot_count, point_stride = struct.unpack_from("<HHHH", buf, OFF_VERSION)
    max_points, flags = struct.unpack_from("<II", buf, OFF_MAX_POINTS)
    latest_seq, write_ns = struct.unpack_from("<QQ", buf, OFF_LATEST_SEQ)
    return {
        "magic": magic,
        "version": version,
        "header_size": header_size,
        "slot_count": slot_count,
        "point_stride": point_stride,
        "max_points": max_points,
        "flags": flags,
        "latest_seq": latest_seq,
        "write_ns": write_ns,
    }


def publish(buf, seq: int, points: np.ndarray, pose=None, timestamp_ns=None,
            flags: int = 0) -> None:
    """Copy a point array into the next slot and publish its sequence."""
    if points.dtype != POINT_DTYPE:
        points = np.ascontiguousarray(points).astype(POINT_DTYPE, copy=False)
    count = len(points)
    hdr = header(buf)
    max_points = hdr["max_points"]
    if count > max_points:
        raise ValueError(f"cloud has {count} points, slot holds {max_points}")

    idx = seq % SLOT_COUNT
    data_off = DATA_OFFSET + idx * slot_bytes(max_points)
    raw = points.tobytes()
    buf[data_off:data_off + len(raw)] = raw

    vmin = np.array([points["x"].min(), points["y"].min(), points["z"].min()], dtype=np.float32)
    vmax = np.array([points["x"].max(), points["y"].max(), points["z"].max()], dtype=np.float32)
    ts = timestamp_ns if timestamp_ns is not None else time.time_ns()
    pose = pose if pose is not None else np.eye(4, dtype=np.float32).ravel()

    meta_off = SLOT_META_OFFSET + idx * SLOT_META_SIZE
    struct.pack_into(SLOT_META_FMT, buf, meta_off,
                     seq, ts, count, flags,
                     float(vmin[0]), float(vmin[1]), float(vmin[2]),
                     float(vmax[0]), float(vmax[1]), float(vmax[2]),
                     *[float(v) for v in pose])

    # publish last; the consumer keys off this
    struct.pack_into("<Q", buf, OFF_WRITE_NS, ts)
    struct.pack_into("<Q", buf, OFF_LATEST_SEQ, seq)


class Frame:
    __slots__ = ("seq", "timestamp_ns", "points", "flags", "min", "max", "pose")

    def __init__(self, seq, timestamp_ns, points, flags, vmin, vmax, pose):
        self.seq = seq
        self.timestamp_ns = timestamp_ns
        self.points = points
        self.flags = flags
        self.min = vmin
        self.max = vmax
        self.pose = pose


def read_latest(buf, last_seq: int = 0):
    """Return the newest complete Frame, or None if nothing new is available."""
    hdr = header(buf)
    if hdr["magic"] != MAGIC or hdr["version"] != VERSION:
        raise ValueError("not a scan_live shared-memory mapping")
    seq = hdr["latest_seq"]
    if not seq or seq == last_seq:
        return None
    if seq <= last_seq:
        return None

    max_points = hdr["max_points"]
    idx = seq % SLOT_COUNT
    meta_off = SLOT_META_OFFSET + idx * SLOT_META_SIZE
    fields = struct.unpack_from(SLOT_META_FMT, buf, meta_off)
    mseq, ts, count, flags = fields[:4]
    vmin = fields[4:7]
    vmax = fields[7:10]
    pose = fields[10:26]
    if mseq != seq or count > max_points or count == 0:
        return None

    data_off = DATA_OFFSET + idx * slot_bytes(max_points)
    nbytes = count * POINT_STRIDE
    raw = bytes(buf[data_off:data_off + nbytes])
    points = np.frombuffer(raw, dtype=POINT_DTYPE).copy()

    # seqlock-style check: did the producer overwrite this slot while we copied?
    if struct.unpack_from("<Q", buf, meta_off)[0] != seq:
        return None
    return Frame(seq, ts, points, flags, vmin, vmax, pose)


def open_mapping(name: str = SHM_NAME):
    from multiprocessing import shared_memory
    return shared_memory.SharedMemory(name=name)


def create_mapping(name: str = SHM_NAME, max_points: int = DEFAULT_MAX_POINTS):
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name, create=True,
                                     size=mapping_size(max_points))
    init_mapping(shm.buf, max_points)
    return shm
