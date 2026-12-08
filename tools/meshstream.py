"""Shared memory for the engine's optimized mesh.

Layout (64-byte header, then vertex data, then index data):

    0  u32 magic 'MESH'
    4  u16 version
    6  u16 header_size
    8  u32 vcount
   12  u32 icount
   16  u64 seq
   24  u32 vcap
   28  u32 icap
   32  ... pad to 64

    verts: float32[4] per vertex (x,y,z,w)   -> vcap * 16 bytes
    idx:   uint32[3] per triangle            -> icap * 4 bytes
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC = 0x4D455348          # 'MESH'
VERSION = 1
HEADER = 64
VDTYPE = np.dtype("<f4")
IDTYPE = np.dtype("<u4")


def size(vcap: int, icap: int) -> int:
    return HEADER + vcap * 16 + icap * 4


def init(buf, vcap: int, icap: int) -> None:
    struct.pack_into("<IHHIIQII", buf, 0, MAGIC, VERSION, HEADER, 0, 0, 0, vcap, icap)


def header(buf) -> dict:
    magic, version, hsize, vcount, icount, seq, vcap, icap = struct.unpack_from(
        "<IHHIIQII", buf, 0)
    return {"magic": magic, "version": version, "header_size": hsize,
            "vcount": vcount, "icount": icount, "seq": seq,
            "vcap": vcap, "icap": icap}


def read(buf):
    h = header(buf)
    if h["magic"] != MAGIC or h["vcount"] == 0:
        return None
    v = np.frombuffer(buf, dtype=VDTYPE, count=h["vcount"] * 4,
                      offset=HEADER).reshape(h["vcount"], 4)
    ioff = HEADER + h["vcap"] * 16
    i = np.frombuffer(buf, dtype=IDTYPE, count=h["icount"],
                      offset=ioff)
    return v, i


def create_mapping(name: str, vcap: int, icap: int):
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name, create=True, size=size(vcap, icap))
    init(shm.buf, vcap, icap)
    return shm


def open_mapping(name: str):
    from multiprocessing import shared_memory
    return shared_memory.SharedMemory(name=name)
