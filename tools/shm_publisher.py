"""Reference producer for the scan_live shared-memory protocol.

This is the P0 stand-in for scanhost.exe: it publishes a synthetic rotating
point cloud at a chosen rate so the Blender add-on and the IPC layer can be
tested without a scanner.

    python tools/shm_publisher.py --points 150000 --hz 10
    python tools/shm_publisher.py --points 500000 --hz 5 --seconds 30
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import scanstream


def make_cloud(n: int) -> np.ndarray:
    t = np.linspace(0, 6 * math.pi, n, dtype=np.float32)
    r = 0.14 + 0.035 * np.sin(9 * t)
    x = r * np.cos(t)
    y = r * np.sin(t)
    z = 0.055 * np.sin(6 * t) + 0.018 * np.cos(15 * t)

    # a little sensor-like noise
    rng = np.random.default_rng(7)
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    xyz += rng.normal(0, 0.0004, xyz.shape).astype(np.float32)

    pts = np.zeros(n, dtype=scanstream.POINT_DTYPE)
    pts["x"], pts["y"], pts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # colour by a mix of height and parameter so structure is visible
    u = (t / (6 * math.pi))
    h = (z - z.min()) / (z.max() - z.min() + 1e-9)
    pts["r"] = np.clip(80 + 175 * u, 0, 255).astype(np.uint8)
    pts["g"] = np.clip(120 + 100 * (1 - h), 0, 255).astype(np.uint8)
    pts["b"] = np.clip(160 + 90 * h, 0, 255).astype(np.uint8)
    pts["q"] = 255
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=scanstream.SHM_NAME)
    ap.add_argument("--points", type=int, default=150_000)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=0, help="0 = forever")
    ap.add_argument("--max-points", type=int, default=scanstream.DEFAULT_MAX_POINTS)
    ap.add_argument("--spin", type=float, default=6.0, help="seconds per revolution")
    args = ap.parse_args()

    if args.points > args.max_points:
        raise SystemExit("--points must be <= --max-points")

    from multiprocessing import shared_memory

    def clear_stale():
        try:
            old = shared_memory.SharedMemory(name=args.name)
            old.close()
            old.unlink()
            time.sleep(0.05)
        except FileNotFoundError:
            pass
        except Exception:
            time.sleep(0.2)

    clear_stale()
    shm = None
    for _ in range(10):
        try:
            shm = scanstream.create_mapping(args.name, args.max_points)
            break
        except FileExistsError:
            clear_stale()
    if shm is None:
        raise SystemExit(f"cannot create mapping {args.name!r}; is another producer running?")
    print(f"mapping  : {args.name}  size={len(shm.buf)/1e6:.1f} MB  max={args.max_points}")
    print(f"cloud    : {args.points} points @ {args.hz:g} Hz; Ctrl+C to stop")

    base = make_cloud(args.points)
    pts = base.copy()
    seq = 0
    start = time.time()
    last = start
    frames = 0
    try:
        while True:
            now = time.time()
            if args.seconds and now - start >= args.seconds:
                break
            ang = (now - start) * (2 * math.pi / max(0.1, args.spin))
            c, s = math.cos(ang), math.sin(ang)
            # rotate about Z so the shape moves but stays in frame
            pts["x"] = base["x"] * c - base["y"] * s
            pts["y"] = base["x"] * s + base["y"] * c
            pts["z"] = base["z"]
            seq += 1
            scanstream.publish(shm.buf, seq, pts)
            frames += 1

            if now - last >= 1.0:
                print(f"  pub {frames} frames  seq={seq}  {args.points} pts")
                frames = 0
                last = now
            sleep = (1.0 / args.hz) - (time.time() - now)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        pass
    finally:
        print("closing")
        try:
            shm.close()
            shm.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
