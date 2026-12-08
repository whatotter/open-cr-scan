import asyncio
import socket
import struct
import os
import json
import time

import numpy as np

import ply_writer
import shm_ply
import meshstream
import scanstream

# thanks to deepseek v4.1 flash for making this for me
# initially used to test the SDK before the blender addon

try:
    from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration
except Exception:      # WebRTC viewer is optional; the Blender path needs none of it
    RTCPeerConnection = RTCSessionDescription = RTCConfiguration = None

WS_PORT = int(os.environ.get("SCAN_WS_PORT", 8765))
TCP_PORT = int(os.environ.get("SCAN_TCP_PORT", 8766))
HTTP_PORT = int(os.environ.get("SCAN_HTTP_PORT", 8080))
VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")
STUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio")
LIVE_PLY = os.path.join(STUDIO_DIR, "live.ply")
LIVE_INTERVAL = 2.0          # seconds between live.ply rewrites
CHUNK = 48 * 1024
MAGIC = b"PTS2"

clients = {}            # ws -> {"rtc": bool}
pcs = set()
channels = set()
agent_writer = None
stats = {"frames": 0, "points": 0, "poses": 0, "rtc_frames": 0, "rtc_drops": 0}

# Real clouds -> Blender monitor.  One mapping per stream so they never
# interleave: the live sweep stays smooth at 20 Hz while the accumulated model
# updates slowly in its own buffer.
SHM_LIVE = os.environ.get("SCAN_SHM_NAME", "scan_live_v1")
SHM_FUSED = os.environ.get("SCAN_SHM_FUSED", "scan_live_fused")
SHM_ACCUM = os.environ.get("SCAN_SHM_ACCUM", "scan_live_accum")
SHM_MESH = os.environ.get("SCAN_SHM_MESH", "scan_live_mesh3")
SHM_MAX = 400_000
ACCUM_MAX = 1_000_000
MESH_VCAP = 2_000_000
MESH_ICAP = 12_000_000         # indices = triangles * 3
shm_maps = {}                 # source -> mapping
mesh_map = None
shm_seqs = {0: 0, 1: 0}
shm_rate = {0: {"n": 0, "t": 0.0}, 1: {"n": 0, "t": 0.0}}


def _attach(name, max_points=SHM_MAX):
    try:
        return scanstream.open_mapping(name)
    except Exception:
        try:
            return scanstream.create_mapping(name, max_points)
        except FileExistsError:
            return scanstream.open_mapping(name)


def init_shared():
    global mesh_map
    shm_maps[0] = _attach(SHM_LIVE, SHM_MAX)
    shm_maps[1] = _attach(SHM_FUSED, SHM_MAX)
    shm_maps[2] = _attach(SHM_ACCUM, ACCUM_MAX)
    for src, name in ((0, SHM_LIVE), (1, SHM_FUSED), (2, SHM_ACCUM)):
        print(f"[shm] {name} -> "
              f"{('live frame', 'fused model', 'accumulated (own fusion)')[src]} "
              f"({shm_maps[src].size/1e6:.1f} MB)")
    try:
        mesh_map = meshstream.open_mapping(SHM_MESH)
    except Exception:
        try:
            mesh_map = meshstream.create_mapping(SHM_MESH, MESH_VCAP, MESH_ICAP)
        except FileExistsError:
            mesh_map = meshstream.open_mapping(SHM_MESH)
    print(f"[shm] {SHM_MESH} -> optimized mesh "
          f"({mesh_map.size/1e6:.1f} MB)")


def publish_cloud(body):
    """Convert a PTS2 cloud into the mapping for its own source."""
    if len(body) < 8:
        return
    source, flags, _pad, count = struct.unpack_from("<BBHI", body, 0)
    if count <= 0:
        return
    shm = shm_maps.get(source)
    if shm is None:
        return

    quant = bool(flags & 4)
    mode = flags & 3
    pos_size = 6 if quant else 12
    attr_size = 3 if mode == 2 else (1 if mode == 1 else 0)
    stride_bytes = pos_size + attr_size
    need = 8 + count * stride_bytes
    if len(body) < need:
        count = (len(body) - 8) // stride_bytes
        if count <= 0:
            return

    max_points = int(scanstream.header(shm.buf)["max_points"])
    stride = max(1, (count + max_points - 1) // max_points)
    n = count // stride
    if n <= 0:
        return

    pos_dtype = "<i2" if quant else "<f4"
    pos = np.frombuffer(body, dtype=pos_dtype, count=count * 3, offset=8)
    pos = pos.reshape(count, 3)[::stride][:n]
    if quant:
        xyz = pos.astype(np.float32) * 0.001
    else:
        xyz = pos.astype(np.float32, copy=True)

    pts = np.zeros(n, dtype=scanstream.POINT_DTYPE)
    pts["x"], pts["y"], pts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    attr_off = 8 + count * pos_size
    if mode == 2:
        rgb = np.frombuffer(body, dtype="u1", count=count * 3, offset=attr_off)
        rgb = rgb.reshape(count, 3)[::stride][:n]
        pts["r"], pts["g"], pts["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    elif mode == 1:
        q = np.frombuffer(body, dtype="u1", count=count, offset=attr_off)[::stride][:n]
        pts["r"] = q
        pts["g"] = q
        pts["b"] = q
    else:
        pts["r"] = 160
        pts["g"] = 160
        pts["b"] = 160
    pts["q"] = 255

    shm_seqs[source] += 1
    scanstream.publish(shm.buf, shm_seqs[source], pts)

    now = time.time()
    st = shm_rate[source]
    st["n"] += 1
    if st["t"] == 0.0:
        st["t"] = now
    elif st["n"] >= 60:
        dt = max(1e-3, now - st["t"])
        name = "fused" if source == 1 else "live"
        print(f"[shm] {name}: {st['n'] / dt:.1f} Hz n={n}")
        st.update(n=0, t=now)


# latest fused cloud, kept so studio apps can pull a PLY at any time
last_body = None
last_fused_ts = 0.0
last_ply_ts = 0.0
ply_lock = asyncio.Lock()


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def cloud_summary():
    if not last_body:
        return "no cloud yet"
    try:
        source, flags, count, _ = ply_writer.parse_message(last_body)
        return f"src={source} {ply_writer.describe(flags)} n={count}"
    except Exception as e:
        return f"bad cloud ({e})"


async def write_live(body):
    """Rewrite studio/live.ply from the newest fused cloud."""
    async with ply_lock:
        try:
            n = await asyncio.to_thread(ply_writer.write_message, LIVE_PLY, body)
            print(f"[ply] live.ply points={n} ({cloud_summary()})")
        except Exception as e:
            print(f"[ply] live write failed: {e}")


async def save_snapshot(tag="scan"):
    """Write a timestamped PLY and return its path (None if nothing captured)."""
    body = last_body
    if body is None:
        return None
    async with ply_lock:
        try:
            path = ply_writer.snapshot_path(STUDIO_DIR, tag)
            n = await asyncio.to_thread(ply_writer.write_message, path, body)
            print(f"[ply] snapshot {os.path.basename(path)} points={n}")
            return path
        except Exception as e:
            print(f"[ply] snapshot failed: {e}")
            return None


async def send_file(writer, full, ctype):
    data = open(full, "rb").read()
    head = (f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\n"
            f"Content-Length: {len(data)}\r\nCache-Control: no-store\r\n\r\n")
    writer.write(head.encode() + data)
    await writer.drain()


async def ws_handler(ws):
    clients[ws] = {"rtc": False}
    print(f"[ws] browser {getattr(ws, 'remote_address', '')} (total {len(clients)})")
    try:
        async for msg in ws:
            try:
                m = json.loads(msg)
                if m.get("type") == "transport":
                    clients[ws]["rtc"] = bool(m.get("rtc"))
                    print(f"[ws] client transport -> {'webrtc' if m['rtc'] else 'websocket'}")
                elif m.get("type") == "cmd":
                    cmd = m.get("cmd")
                    if agent_writer is not None:
                        body = json.dumps(m).encode()
                        agent_writer.write(struct.pack("<I", 1 + len(body)) + bytes([3]) + body)
                        await agent_writer.drain()
                        print(f"[cmd] -> agent {m}")
                        if cmd == "pause":
                            asyncio.create_task(save_snapshot("paused"))
                    else:
                        # drive the standalone host instead of the Frida agent
                        name = {"start": "start", "pause": "stop",
                                "stop": "stop", "reset": "reset",
                                "finish": "finish"}.get(str(cmd))
                        if name:
                            try:
                                _write_host_cmd(name)
                                print(f"[cmd] -> host {name}")
                                await ws_broadcast_text(json.dumps({
                                    "type": "ctl",
                                    "state": "scanning" if name in ("start", "reset")
                                             else "paused",
                                    "ok": True, "msg": name}))
                            except Exception as e:
                                await ws.send(json.dumps(
                                    {"type": "ctl", "ok": False, "msg": str(e)}))
            except Exception:
                pass
    except Exception:
        pass
    finally:
        clients.pop(ws, None)
        print(f"[ws] left (total {len(clients)})")


async def ws_broadcast_binary(payload):
    dead = []
    for ws, meta in list(clients.items()):
        if meta.get("rtc"):
            continue
        try:
            await ws.send(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.pop(ws, None)


async def ws_broadcast_text(text):
    dead = []
    for ws in list(clients):
        try:
            await ws.send(text)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.pop(ws, None)


def rtc_broadcast(payload):
    """payload = b'PTS2' + source + pad + count + xyz"""
    if not channels:
        return
    total = max(1, (len(payload) + CHUNK - 1) // CHUNK)
    frame_id = stats["frames"] & 0xFFFFFFFF
    for ch in list(channels):
        if ch.readyState != "open":
            channels.discard(ch)
            continue
        try:
            for i in range(total):
                chunk = payload[i * CHUNK:(i + 1) * CHUNK]
                ch.send(struct.pack("<4sIHH", b"WSP2", frame_id, i, total) + chunk)
            stats["rtc_frames"] += 1
        except Exception:
            stats["rtc_drops"] += 1
            channels.discard(ch)


def rtc_broadcast_image(frame):
    """Small binary message (jpeg) over the data channel."""
    if not channels:
        return
    for ch in list(channels):
        if ch.readyState != "open":
            channels.discard(ch)
            continue
        try:
            ch.send(frame)
        except Exception:
            channels.discard(ch)


async def tcp_handler(reader, writer):
    global agent_writer, last_body, last_fused_ts, last_ply_ts
    agent_writer = writer
    print("[tcp] agent connected")
    try:
        while True:
            head = await reader.readexactly(4)
            total = struct.unpack("<I", head)[0]
            kind = (await reader.readexactly(1))[0]
            body = await reader.readexactly(total - 1)

            if kind == 1:
                source = body[0]
                flags = body[1]
                count = struct.unpack_from("<I", body, 4)[0]
                payload = MAGIC + bytes([source, flags, 0, 0]) + struct.pack("<I", count) + body[8:]
                stats["frames"] += 1
                stats["points"] = count

                # publish the real fused/live cloud to Blender
                publish_cloud(body)

                # keep the newest fused cloud for studio export; fall back to
                # the live frame cloud only until the first fusion arrives
                if count:
                    now = time.time()
                    if source == 1:
                        last_body = body
                        last_fused_ts = now
                        if now - last_ply_ts >= LIVE_INTERVAL:
                            last_ply_ts = now
                            asyncio.create_task(write_live(body))
                    elif last_body is None:
                        last_body = body

                if stats["frames"] % 60 == 0:
                    print(f"[tcp] frame {stats['frames']} src={source} points={count} "
                          f"ws={len(clients)} rtc={len(channels)}")
                await ws_broadcast_binary(payload)
                rtc_broadcast(payload)
            elif kind == 2:
                stats["poses"] += 1
                await ws_broadcast_text(body.decode(errors="replace"))
            elif kind == 4:
                # body: id(1) pad(3) w(2) h(2) then jpeg
                frame = b"PIX1" + body
                await ws_broadcast_binary(frame)
                rtc_broadcast_image(frame)
    except (asyncio.IncompleteReadError, ConnectionResetError):
        pass
    finally:
        print("[tcp] agent disconnected")
        agent_writer = None
        try:
            writer.close()
        except Exception:
            pass


async def handle_offer(offer):
    if RTCPeerConnection is None:
        raise RuntimeError("aiortc not installed - WebRTC viewer disabled")
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pcs.add(pc)

    @pc.on("datachannel")
    def on_datachannel(channel):
        print(f"[rtc] datachannel '{channel.label}' open")
        channels.add(channel)

        @channel.on("close")
        def on_close():
            channels.discard(channel)

    @pc.on("connectionstatechange")
    async def on_state():
        print(f"[rtc] state={pc.connectionState}")
        if pc.connectionState in ("failed", "closed"):
            channels.clear()
            await pc.close()
            pcs.discard(pc)

    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type=offer["type"]))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def http_handler(reader, writer):
    try:
        request = await reader.read(65536)
        head, _, rest = request.partition(b"\r\n\r\n")
        lines = head.decode(errors="replace").split("\r\n")
        method, path, _ = (lines[0].split(" ") + ["", ""])[:3]

        if method == "POST" and path.startswith("/cmd"):
            clen = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":")[1].strip())
            body = rest
            while len(body) < clen:
                body += await reader.read(clen - len(body))
            try:
                payload = json.loads(body.decode())
                if not payload.get("type"):
                    payload["type"] = "cmd"
                if agent_writer is None:
                    resp = {"ok": False, "error": "agent not connected"}
                else:
                    data = json.dumps(payload).encode()
                    agent_writer.write(struct.pack("<I", 1 + len(data)) + bytes([3]) + data)
                    await agent_writer.drain()
                    resp = {"ok": True, "sent": payload}
                    if payload.get("cmd") == "pause":
                        asyncio.create_task(snapshot_fused("paused"))
                    elif payload.get("cmd") == "stop":
                        asyncio.create_task(snapshot_fused("final"))
                        asyncio.create_task(snapshot_mesh("mesh"))
            except Exception as e:
                resp = {"ok": False, "error": str(e)}
            out = json.dumps(resp).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                         + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
            await writer.drain()
            return

        if method == "GET" and path.startswith("/status"):
            import os as _os
            here = _os.path.dirname(_os.path.abspath(__file__))
            spath = _os.path.join(here, "..", "analysis", "frida", "agent_status.json")
            st = {}
            try:
                with open(spath, encoding="utf-8") as f:
                    st = json.load(f)
            except Exception:
                st = {}
            try:
                with open(_os.path.join(here, "..", "host_state.txt"), encoding="utf-8") as f:
                    st["host_state"] = f.read().strip()
            except Exception:
                st["host_state"] = ""
            mp = os.path.join(STUDIO_DIR, "mesh.obj")
            try:
                st["mesh_obj"] = mp
                st["mesh_mtime"] = os.path.getmtime(mp)
                st["mesh_size"] = os.path.getsize(mp)
            except OSError:
                st["mesh_obj"] = mp
                st["mesh_mtime"] = 0
                st["mesh_size"] = 0
            st["studio_dir"] = STUDIO_DIR
            out = json.dumps(st).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                         b"Access-Control-Allow-Origin: *\r\n"
                         + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
            await writer.drain()
            return

        if method == "POST" and path.startswith("/hostsettings"):
            clen = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":")[1].strip())
            body = rest
            while len(body) < clen:
                body += await reader.read(clen - len(body))
            try:
                payload = json.loads(body.decode() or "{}")
                import os as _os
                here = _os.path.dirname(_os.path.abspath(__file__))
                spath = _os.path.join(here, "..", "host_settings.txt")
                with open(spath, "w", encoding="utf-8") as f:
                    for k, v in payload.items():
                        f.write(f"{k} {v}\n")
                print(f"[hostsettings] {payload}")
                resp = {"ok": True, "settings": payload}
            except Exception as e:
                resp = {"ok": False, "error": str(e)}
            out = json.dumps(resp).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                         b"Access-Control-Allow-Origin: *\r\n"
                         + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
            await writer.drain()
            return

        if method == "POST" and path.startswith("/hostcmd"):
            clen = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":")[1].strip())
            body = rest
            while len(body) < clen:
                body += await reader.read(clen - len(body))
            try:
                payload = json.loads(body.decode() or "{}")
                cmd = str(payload.get("cmd", "")).strip()
                import os as _os
                here = _os.path.dirname(_os.path.abspath(__file__))
                cpath = _os.path.join(here, "..", "host_cmd.txt")
                with open(cpath, "w", encoding="utf-8") as f:
                    f.write(cmd + "\n")
                print(f"[hostcmd] {cmd}")
                resp = {"ok": True, "cmd": cmd}
            except Exception as e:
                resp = {"ok": False, "error": str(e)}
            out = json.dumps(resp).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                         b"Access-Control-Allow-Origin: *\r\n"
                         + f"Content-Length: {len(out)}\r\n\r\n".encode() + out)
            await writer.drain()
            return

        if method == "POST" and path.startswith("/offer"):
            clen = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    clen = int(line.split(":")[1].strip())
            body = rest
            while len(body) < clen:
                body += await reader.read(clen - len(body))
            try:
                offer = json.loads(body.decode())
                answer = await handle_offer(offer)
                data = json.dumps(answer).encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             + f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
            except Exception as e:
                msg = f'{{"error":"{e}"}}'.encode()
                writer.write(b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n"
                             + f"Content-Length: {len(msg)}\r\n\r\n".encode() + msg)
            await writer.drain()
            return

        clean = path.split("?")[0]

        if clean in ("/", ""):
            clean = "/index.html"
        rel = clean.lstrip("/")
        full = os.path.normpath(os.path.join(VIEWER_DIR, rel))
        if not full.startswith(os.path.abspath(VIEWER_DIR)) or not os.path.isfile(full):
            writer.write(b"HTTP/1.1 404 Not Found\r\n\r\n")
            await writer.drain()
            return
        ctype = {".html": "text/html", ".js": "application/javascript",
                 ".css": "text/css"}.get(os.path.splitext(full)[1], "application/octet-stream")
        await send_file(writer, full, ctype)
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def ply_tick():
    """Rewrite live.ply from the fused shared-memory stream when it changes."""
    last = 0
    while True:
        await asyncio.sleep(2.0)
        m = shm_maps.get(1)
        if m is None:
            continue
        try:
            f = scanstream.read_latest(m.buf, last)
            if f is None or len(f.points) == 0:
                continue
            last = f.seq
            blob = shm_ply.build(f.points)
            await asyncio.to_thread(ply_writer.write_atomic, LIVE_PLY, blob)
        except Exception as e:
            print(f"[ply] shm write failed: {e}")


async def snapshot_fused(tag="scan"):
    m = shm_maps.get(1)
    if m is None:
        return None
    try:
        f = scanstream.read_latest(m.buf, 0)
        if f is None or len(f.points) == 0:
            return None
        blob = shm_ply.build(f.points)
        path = ply_writer.snapshot_path(STUDIO_DIR, tag)
        await asyncio.to_thread(ply_writer.write_atomic, path, blob)
        print(f"[ply] snapshot {os.path.basename(path)} points={len(f.points)}")
        return path
    except Exception as e:
        print(f"[ply] snapshot failed: {e}")
        return None


def build_obj(v, idx):
    import io
    # defensive: only whole triangles can be written as faces
    tri = (len(idx) // 3) * 3
    if tri != len(idx):
        print(f"[mesh] warning: {len(idx)} indices is not a multiple of 3, "
              f"using {tri}")
        idx = idx[:tri]
    idx = idx.reshape(-1, 3)
    buf = io.StringIO()
    np.savetxt(buf, v[:, :3], fmt="v %.6f %.6f %.6f")
    np.savetxt(buf, idx + 1, fmt="f %d %d %d")
    return buf.getvalue().encode()


def _host_file(name):
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", name)


def _write_host_cmd(cmd):
    with open(_host_file("host_cmd.txt"), "w", encoding="utf-8") as f:
        f.write(cmd + "\n")


def _pts2(source, flags, pos, attr=None):
    n = len(pos)
    body = (b"PTS2" + bytes([source & 0xFF, flags & 0xFF, 0, 0]) +
            struct.pack("<I", n) + pos.tobytes())
    return body + (attr if attr is not None else b"")


async def shm_ws_tick():
    """Feed browser viewers from shared memory: clouds, model, pose, info,
    state and the camera image."""
    import struct as _struct
    last_seq = 0
    last_mesh = -1
    last_img = -1
    last_state = None
    last_pose_t = 0.0
    last_info_t = 0.0
    last_mesh_t = 0.0
    last_img_t = 0.0
    frame = None
    fps_n = 0
    fps_t = time.time()
    while True:
        await asyncio.sleep(0.05)
        m = shm_maps.get(0)
        if m is None or not clients:
            continue
        now = time.time()
        try:
            hdr = scanstream.header(m.buf)
            if hdr["latest_seq"] != last_seq:
                got = scanstream.read_latest(m.buf, last_seq)
                if got is not None:
                    last_seq = got.seq
                    frame = got
                    pts = got.points
                    n = len(pts)
                    if n:
                        if n > 150000:
                            step = (n + 150000 - 1) // 150000
                            pts = pts[::step]
                            n = len(pts)
                        pos = np.empty((n, 3), dtype=np.float32)
                        pos[:, 0] = pts["x"]
                        pos[:, 1] = pts["y"]
                        pos[:, 2] = pts["z"]
                        q = np.empty(n, dtype=np.uint8)
                        q[:] = pts["q"]
                        payload = _pts2(0, 1, pos, q.tobytes())
                        await ws_broadcast_binary(payload)
                        fps_n += 1
                        try:
                            rtc_broadcast(payload)
                        except Exception:
                            pass
        except Exception:
            pass

        # pose for Follow
        if frame is not None and now - last_pose_t >= 0.1:
            last_pose_t = now
            try:
                pose = [float(v) for v in (frame.pose or [])]
                if len(pose) >= 12:
                    await ws_broadcast_text(json.dumps(
                        {"type": "pose", "m0": pose, "m1": pose}))
            except Exception:
                pass

        # info: fps, frames, distance, tracking
        if frame is not None and now - last_info_t >= 1.0:
            last_info_t = now
            try:
                flags, = _struct.unpack_from("<I", m.buf, 16)
                dist = (flags >> 8) & 0xFFFF
                fps = fps_n / max(0.001, now - fps_t)
                fps_n = 0
                fps_t = now
                await ws_broadcast_text(json.dumps({
                    "type": "info",
                    "fps": round(fps, 1),
                    "frames": int(getattr(frame, "seq", 0)),
                    "distance": int(dist),
                    "tracking": 0 if (getattr(frame, "flags", 0) & 0xFF) <= 1 else 1,
                }))
            except Exception:
                pass

        # scan state (start/stop from the browser or the panel)
        try:
            with open(_host_file("host_state.txt"), encoding="utf-8") as f:
                hs = f.read().strip()
            st = "scanning" if hs.startswith("scanning") else "paused"
            if hs != last_state:
                last_state = hs
                await ws_broadcast_text(json.dumps(
                    {"type": "ctl", "state": st, "silent": True}))
        except Exception:
            pass

        # fused model (source 1) when the mesh mapping changes
        if now - last_mesh_t >= 2.0:
            last_mesh_t = now
            try:
                mm = mesh_map
                if mm is not None:
                    mh = meshstream.header(mm.buf)
                    if mh["seq"] != last_mesh and mh["vcount"]:
                        gotm = meshstream.read(mm.buf)
                        if gotm is not None:
                            v, _idx = gotm
                            last_mesh = mh["seq"]
                            vv = v.reshape(-1, 4)[:, :3]
                            if len(vv) > 150000:
                                vv = vv[:: (len(vv) + 150000 - 1) // 150000]
                            payload = _pts2(1, 0, np.ascontiguousarray(vv, dtype=np.float32))
                            await ws_broadcast_binary(payload)
                            try:
                                rtc_broadcast(payload)
                            except Exception:
                                pass
            except Exception:
                pass

        # camera image
        if now - last_img_t >= 0.2:
            last_img_t = now
            im = shm_maps.get("img")
            if im is None:
                try:
                    from multiprocessing import shared_memory
                    shm_maps["img"] = shared_memory.SharedMemory(
                        name="scan_live_img1")
                    im = shm_maps["img"]
                except Exception:
                    im = None
            if im is not None:
                try:
                    import struct as _s
                    b = im.buf
                    magic, = _s.unpack_from("<I", b, 0)
                    if magic == 0x534C4931:
                        w, h, st, fmt = _s.unpack_from("<HHHH", b, 8)
                        seq, nbytes = _s.unpack_from("<II", b, 16)
                        if seq != last_img and w and h and nbytes:
                            off = 64 + (seq & 1) * (1280 * 1024 * 4)
                            raw = bytes(b[off:off + w * h * 4])
                            last_img = seq
                            try:
                                from PIL import Image
                                import io as _io
                                img = Image.frombytes("RGBA", (w, h), raw)
                                buf = _io.BytesIO()
                                img.convert("RGB").save(buf, format="JPEG", quality=72)
                                jpg = buf.getvalue()
                                body = (_s.pack("<B3xHH", 0, w, h) + jpg)
                                payload = b"PIX1" + body
                                await ws_broadcast_binary(payload)
                                try:
                                    rtc_broadcast_image(payload)
                                except Exception:
                                    pass
                            except Exception:
                                pass
                except Exception:
                    pass


async def mesh_tick():
    """Write the engine's optimized mesh to studio/mesh.obj when it changes."""
    last = 0
    while True:
        await asyncio.sleep(1.5)
        if mesh_map is None:
            continue
        try:
            h = meshstream.header(mesh_map.buf)
            if h["seq"] == last or h["vcount"] == 0:
                continue
            got = meshstream.read(mesh_map.buf)
            if got is None:
                continue
            v, idx = got
            last = h["seq"]
            raw = os.path.join(STUDIO_DIR, "mesh_raw.npz")
            await asyncio.to_thread(lambda: np.savez_compressed(raw, v=v, idx=idx))
            blob = build_obj(v, idx)
            path = os.path.join(STUDIO_DIR, "mesh.obj")
            await asyncio.to_thread(lambda: open(path, "wb").write(blob))
            print(f"[mesh] wrote mesh.obj v={len(v)} f={len(idx)//3} "
                  f"({len(blob)/1e6:.1f} MB)")
        except Exception as e:
            print(f"[mesh] write failed: {e}")


async def snapshot_mesh(tag="mesh"):
    """Write a timestamped OBJ of the current engine mesh."""
    if mesh_map is None:
        return None
    try:
        got = meshstream.read(mesh_map.buf)
        if got is None:
            return None
        v, idx = got
        base = os.path.join(STUDIO_DIR, f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}")
        path = base + ".obj"
        n = 1
        while os.path.exists(path):
            path = f"{base}_{n}.obj"
            n += 1
        blob = await asyncio.to_thread(build_obj, v, idx)
        await asyncio.to_thread(lambda: open(path, "wb").write(blob))
        print(f"[mesh] snapshot {os.path.basename(path)} "
              f"v={len(v)} f={len(idx)//3}")
        return path
    except Exception as e:
        print(f"[mesh] snapshot failed: {e}")
        return None


async def main():
    import websockets
    os.makedirs(STUDIO_DIR, exist_ok=True)
    init_shared()
    asyncio.create_task(ply_tick())
    asyncio.create_task(mesh_tick())
    asyncio.create_task(shm_ws_tick())
    ip = lan_ip()
    print(f"viewer   : http://{ip}:{HTTP_PORT}/")
    print(f"studio   : {LIVE_PLY}")
    print(f"blender  : {SHM_LIVE} (live)  |  {SHM_FUSED} (accumulated)")
    print(f"webrtc   : POST /offer on the same port")
    print(f"agent in : tcp 127.0.0.1:{TCP_PORT}")
    async with await websockets.serve(ws_handler, "0.0.0.0", WS_PORT, max_size=None), \
               await asyncio.start_server(tcp_handler, "127.0.0.1", TCP_PORT), \
               await asyncio.start_server(http_handler, "0.0.0.0", HTTP_PORT):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
