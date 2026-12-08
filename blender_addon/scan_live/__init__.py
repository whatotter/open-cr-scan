"""Scan Live — a thin Blender monitor for scanhost.

Install: put the `scan_live` folder in Blender's add-ons directory, or zip the
folder and use Preferences > Add-ons > Install.  Enable "Scan Live".

The add-on does not capture or process anything.  It attaches to a named
shared-memory mapping published by scanhost (or by tools/shm_publisher.py) and
renders the newest point cloud with a GPU point batch.

Blender 5.x is the target; it also works on 4.2+ where the GPU API is the same.
"""

bl_info = {
    "name": "Scan Live",
    "author": "local",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > Scan Live",
    "description": "Live point-cloud monitor for the scanhost shared-memory stream",
    "category": "3D View",
}

import struct
import threading
import time
import traceback

import bpy
import gpu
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
DEFAULT_SHM = "scan_live_v1"
DEFAULT_RAW_SHM = "scan_live_raw1"
DEFAULT_IMG_SHM = "scan_live_img1"
DEFAULT_MESH_SHM = "scan_live_mesh3"
_MESH_CACHE = {"mapping": None, "name": None}
_last_tag = 0.0


def _mesh_info():
    """(fusion_running, vcount, icount) from the mesh mapping, or None."""
    try:
        if (_MESH_CACHE["mapping"] is None
                or _MESH_CACHE["name"] != DEFAULT_MESH_SHM):
            _MESH_CACHE["mapping"] = Mapping(DEFAULT_MESH_SHM)
            _MESH_CACHE["name"] = DEFAULT_MESH_SHM
        buf = _MESH_CACHE["mapping"].buf
        state, = struct.unpack_from("<I", buf, 32)
        vcount, icount = struct.unpack_from("<II", buf, 8)
        return state, vcount, icount
    except Exception:
        return None

OFF_MAGIC = 0
OFF_VERSION = 4
OFF_HEADER_SIZE = 6
OFF_SLOT_COUNT = 8
OFF_POINT_STRIDE = 10
OFF_MAX_POINTS = 12
OFF_LATEST_SEQ = 24
OFF_WRITE_NS = 32
SLOT_META_FMT = "<QQII3f3f16f"

POINT_DTYPE = np.dtype({
    "names": ["x", "y", "z", "r", "g", "b", "q"],
    "formats": ["<f4", "<f4", "<f4", "u1", "u1", "u1", "u1"],
    "offsets": [0, 4, 8, 12, 13, 14, 15],
    "itemsize": 16,
})


def mapping_size(max_points=DEFAULT_MAX_POINTS):
    return DATA_OFFSET + SLOT_COUNT * max_points * POINT_STRIDE


def read_header(buf):
    magic, = struct.unpack_from("<I", buf, OFF_MAGIC)
    version, header_size, slot_count, point_stride = struct.unpack_from(
        "<HHHH", buf, OFF_VERSION)
    max_points, flags = struct.unpack_from("<II", buf, OFF_MAX_POINTS)
    latest_seq, write_ns = struct.unpack_from("<QQ", buf, OFF_LATEST_SEQ)
    return {
        "magic": magic, "version": version, "header_size": header_size,
        "slot_count": slot_count, "point_stride": point_stride,
        "max_points": max_points, "flags": flags,
        "latest_seq": latest_seq, "write_ns": write_ns,
    }


class CloudFrame:
    __slots__ = ("seq", "points", "vmin", "vmax", "timestamp_ns", "pose", "flags")

    def __init__(self, seq, points, vmin, vmax, timestamp_ns, pose=None, flags=0):
        self.seq = seq
        self.points = points
        self.vmin = vmin
        self.vmax = vmax
        self.timestamp_ns = timestamp_ns
        self.pose = pose
        self.flags = flags


def read_latest(buf, last_seq):
    hdr = read_header(buf)
    if hdr["magic"] != MAGIC or hdr["version"] != VERSION:
        raise ValueError("not a scan_live mapping (bad magic/version)")
    seq = hdr["latest_seq"]
    if seq == 0 or seq <= last_seq:
        return None
    max_points = hdr["max_points"]
    idx = seq % SLOT_COUNT
    meta_off = SLOT_META_OFFSET + idx * SLOT_META_SIZE
    fields = struct.unpack_from(SLOT_META_FMT, buf, meta_off)
    mseq, ts, count, flags = fields[:4]
    vmin = fields[4:7]
    vmax = fields[7:10]
    if mseq != seq or count > max_points or count == 0:
        return None
    data_off = DATA_OFFSET + idx * max_points * POINT_STRIDE
    raw = bytes(buf[data_off:data_off + count * POINT_STRIDE])
    pts = np.frombuffer(raw, dtype=POINT_DTYPE).copy()
    if struct.unpack_from("<Q", buf, meta_off)[0] != seq:
        return None
    return CloudFrame(seq, pts, vmin, vmax, ts, fields[10:26], flags)


class Mapping:
    """Attach to the named mapping, with a mmap fallback on Windows."""

    def __init__(self, name):
        self.name = name
        self._shm = None
        self._mmap = None
        try:
            from multiprocessing import shared_memory
            self._shm = shared_memory.SharedMemory(name=name)
            self.buf = self._shm.buf
            self.size = len(self.buf)
        except Exception:
            import mmap
            self._mmap = mmap.mmap(-1, mapping_size(), tagname=name)
            self.buf = memoryview(self._mmap)
            self.size = len(self._mmap)

    def close(self):
        try:
            if self._shm is not None:
                self._shm.close()
            if self._mmap is not None:
                self._mmap.close()
        except Exception:
            pass


class ReaderThread(threading.Thread):
    daemon = True

    def __init__(self, mapping):
        super().__init__(name="scanlive-reader")
        self.mapping = mapping
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.count = 0
        self.error = None
        # skip whatever is already in the mapping: on a fresh connect the
        # buffer still holds the previous session's last frame
        try:
            self._last_seq = read_header(mapping.buf)["latest_seq"]
        except Exception:
            self._last_seq = 0

    def run(self):
        while not self.stop.is_set():
            try:
                frame = read_latest(self.mapping.buf, self._last_seq)
                if frame is not None:
                    self._last_seq = frame.seq
                    with self.lock:
                        self.latest = frame
                        self.count += 1
            except Exception as exc:
                self.error = str(exc)
                break
            time.sleep(0.008)

    def take(self):
        with self.lock:
            frame, self.latest = self.latest, None
        return frame


class State:
    mapping = None
    reader = None
    raw_mapping = None
    raw_reader = None
    raw_batch = None
    raw_points = 0
    raw_error = ""
    raw_retry_at = 0.0
    raw_last = 0.0
    img_mapping = None
    img_tex = None
    img_seq = 0
    img_w = 0
    img_h = 0
    img_retry_at = 0.0
    img_mode = ""
    img = None
    dist_state = -1
    dist_value = 0
    level = None
    last_xyz = None
    auto_level = False
    auto_level_at = 0.0
    batch = None
    vbuf = None
    seq = 0
    points = 0
    point_size = 7.5
    track = 0
    markers = 0
    max_points = 200_000
    fps = 0.0
    last_t = 0.0
    frames = 0
    ms = 0.0
    error = ""
    connected = False
    name = DEFAULT_SHM


STATE = State()
_reconnect_at = 0.0
_VERT_FMT = None
_SHADER = None
_DRAW_HANDLE = None
_FEED_HANDLE = None


def _gpu_objects():
    global _VERT_FMT, _SHADER
    if _VERT_FMT is None:
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
        fmt.attr_add(id="color", comp_type="U8", len=4, fetch_mode="INT_TO_FLOAT_UNIT")
        _VERT_FMT = fmt
    if _SHADER is None:
        _SHADER = gpu.shader.from_builtin("POINT_FLAT_COLOR")
    return _VERT_FMT, _SHADER


_WORLD_M = None


def _world_matrix():
    """SDK world is OpenCV-style (+Y down, +Z forward); Blender is Z-up."""
    global _WORLD_M
    if _WORLD_M is None:
        from mathutils import Matrix
        import math as _math
        _WORLD_M = Matrix.Rotation(-_math.pi / 2.0, 4, "X")
    return _WORLD_M


def _display_matrix():
    """Base world fix plus the user's level rotation (if any)."""
    m = _world_matrix()
    lvl = getattr(STATE, "level", None)
    if lvl is not None:
        m = lvl @ m
    return m


def _make_batch(frame, pose=None):
    pts = frame.points
    n = len(pts)
    if n == 0:
        return None
    cap = int(STATE.max_points)
    if cap > 0 and n > cap:
        step = (n + cap - 1) // cap
        pts = pts[::step]
        n = len(pts)
    fmt, shader = _gpu_objects()

    xyz = np.empty((n, 3), dtype=np.float32)
    xyz[:, 0] = pts["x"]
    xyz[:, 1] = pts["y"]
    xyz[:, 2] = pts["z"]
    if pose is not None:
        # raw frames are in scanner camera space -> place them with the pose
        try:
            m = np.asarray(pose, dtype=np.float32).reshape(4, 4)
            xyz = xyz @ m[:3, :3].T + m[:3, 3]
        except Exception:
            pass
    try:
        r = np.array(_display_matrix(), dtype=np.float32)
        xyz = xyz @ r[:3, :3].T + r[:3, 3]
    except Exception:
        pass
    if pose is None:
        STATE.last_xyz = xyz

    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, 0] = pts["r"]
    rgba[:, 1] = pts["g"]
    rgba[:, 2] = pts["b"]
    rgba[:, 3] = 255

    vbuf = gpu.types.GPUVertBuf(fmt, n)
    vbuf.attr_fill("pos", xyz)
    vbuf.attr_fill("color", rgba)
    batch = gpu.types.GPUBatch(type="POINTS", buf=vbuf)
    STATE.vbuf = vbuf          # keep alive
    return batch, n


def _draw_overlay():
    """Big tracking/status text in the 3D viewport (POST_PIXEL)."""
    if not getattr(bpy.context.scene, "scanlive_overlay", True):
        return
    try:
        import blf
        code = STATE.track - 1 if STATE.track else None
        names = {0: "TRACKING OK", 1: "TRACKING LOST", 2: "TRACKING AMBIGUOUS",
                 3: "FEW POINTS", 4: "TEXTURELESS", 5: "MARKERLESS",
                 6: "MOVING TOO FAST"}
        if code is None:
            text, rgba = "TRACKING --", (0.7, 0.7, 0.7, 1.0)
        elif code == 0:
            text, rgba = names[0], (0.2, 1.0, 0.3, 1.0)
        else:
            text, rgba = names.get(code, f"TRACKING {code}"), (1.0, 0.15, 0.1, 1.0)
        blf.size(0, 26)
        blf.color(0, *rgba)
        blf.position(0, 28, 64, 0)
        blf.draw(0, text)
        blf.size(0, 16)
        blf.color(0, 0.85, 0.85, 0.85, 1.0)
        blf.position(0, 28, 38, 0)
        blf.draw(0, f"{STATE.points:,} pts   {STATE.fps:.0f} fps"
                     + (f"   markers {STATE.markers}" if STATE.markers else ""))
        if STATE.raw_points:
            blf.size(0, 16)
            blf.color(0, 0.72, 0.78, 0.9, 1.0)
            blf.position(0, 28, 18, 0)
            blf.draw(0, f"raw feed {STATE.raw_points:,} pts")
        _draw_distance()
    except Exception:
        pass


def _draw():
    try:
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set("ALPHA")
        gpu.state.point_size_set(float(STATE.point_size))
        if STATE.batch is not None:
            STATE.batch.draw(_SHADER)
        if STATE.raw_batch is not None:
            STATE.raw_batch.draw(_SHADER)
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set("NONE")
    except Exception:
        # avoid spamming the console every redraw
        STATE.error = traceback.format_exc(limit=1)


def _set_point_size(self, context):
    STATE.point_size = float(self.scanlive_point_size)


def _set_max_points(self, context):    STATE.max_points = int(self.scanlive_max_points)


_SCANNER = {"obj": None, "last": None}
# the SDK pose is OpenCV-style (+Z forward, +Y down); Blender cameras look -Z
_SCANNER_FIX = None


def _update_scanner_camera(pose):
    """Move a camera object to the scanner's pose (4x4, row-major doubles)."""
    global _SCANNER_FIX
    from mathutils import Matrix
    import math as _math
    if _SCANNER_FIX is None:
        _SCANNER_FIX = Matrix.Rotation(_math.pi, 4, "X")
    try:
        if _SCANNER["obj"] is None:
            obj = bpy.data.objects.get("scan_scanner")
            if obj is None:
                cam = bpy.data.cameras.new("scan_scanner")
                cam.lens = 22
                cam.clip_start = 0.005      # scanner works at 15-30 cm
                cam.display_size = 0.03     # ~3 cm gizmo next to a 15 cm scan
                obj = bpy.data.objects.new("scan_scanner", cam)
                scene = getattr(bpy.context, "scene", None) or bpy.data.scenes[0]
                scene.collection.objects.link(obj)
            _SCANNER["obj"] = obj
        m = Matrix((tuple(pose[0:4]), tuple(pose[4:8]),
                    tuple(pose[8:12]), tuple(pose[12:16])))
        cam = _SCANNER["obj"].data
        cam.display_size = 0.03
        cam.clip_start = 0.005
        _SCANNER["obj"].matrix_world = _display_matrix() @ m @ _SCANNER_FIX
        _SCANNER["last"] = tuple(pose[12:15])
    except Exception as exc:
        print(f"[scan_live] scanner camera update failed: {exc}")


def _view_wants_raw():
    try:
        sc = bpy.context.scene or bpy.data.scenes[0]
        return getattr(sc, "scanlive_view", "SCAN") in ("RAW", "BOTH")
    except Exception:
        return False


IMG_MAGIC = 0x534C4931
IMG_HDR = 64
IMG_MAXB = 1280 * 1024 * 4

_PERSIST = (
    "scanlive_voxel", "scanlive_fusion_voxel", "scanlive_accuracy",
    "scanlive_fov", "scanlive_fuse", "scanlive_scan_type",
    "scanlive_depth_min", "scanlive_depth_max", "scanlive_ir_exp",
    "scanlive_laser", "scanlive_fill_light",
    "scanlive_point_size", "scanlive_max_points", "scanlive_view",
    "scanlive_feed", "scanlive_autolevel",
    "scanlive_relay",
    "scanlive_close_mesh", "scanlive_fill_mm", "scanlive_smooth",
    "scanlive_max_tris", "scanlive_mesh_output",
)


def _settings_path():
    try:
        return bpy.utils.user_resource("CONFIG", path="scan_live_settings.json",
                                       create=True)
    except Exception:
        return None


def _save_settings():
    path = _settings_path()
    if not path:
        return
    try:
        import json
        sc = bpy.context.scene or bpy.data.scenes[0]
        data = {}
        for prop in _PERSIST:
            if hasattr(sc, prop):
                data[prop] = getattr(sc, prop)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    except Exception as exc:
        print(f"[scan_live] settings save failed: {exc}")


def _load_settings():
    path = _settings_path()
    if not path:
        return
    try:
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        sc = bpy.context.scene or bpy.data.scenes[0]
        for prop, val in data.items():
            if prop in _PERSIST and hasattr(sc, prop):
                try:
                    setattr(sc, prop, val)
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[scan_live] settings load failed: {exc}")


def _feed_wanted():
    try:
        sc = bpy.context.scene or bpy.data.scenes[0]
        return bool(getattr(sc, "scanlive_feed", False))
    except Exception:
        return False


def _attach_img(now):
    if STATE.img_mapping is not None:
        return True
    if now < STATE.img_retry_at:
        return False
    STATE.img_retry_at = now + 2.0
    try:
        STATE.img_mapping = Mapping(DEFAULT_IMG_SHM)
        STATE.img_seq = 0
        return True
    except Exception as exc:
        STATE.img_mapping = None
        STATE.error = f"camera feed: {exc}"
        return False


def _drop_img():
    if STATE.img_mapping is not None:
        STATE.img_mapping.close()
    STATE.img_mapping = None
    STATE.img_tex = None
    STATE.img_seq = 0
    STATE.img_w = 0
    STATE.img_h = 0


def _read_img(buf):
    magic, = struct.unpack_from("<I", buf, 0)
    if magic != IMG_MAGIC:
        raise ValueError("not a scan_live image mapping")
    w, h, st, fmt = struct.unpack_from("<HHHH", buf, 8)
    seq, nbytes = struct.unpack_from("<II", buf, 16)
    if not seq or w == 0 or h == 0 or nbytes < w * h * 4:
        return None
    off = IMG_HDR + (seq & 1) * IMG_MAXB
    return seq, w, h, bytes(buf[off:off + w * h * 4])


def _feed_texture(w, h, data):
    """Build a GPUTexture for one RGBA frame, trying the supported paths."""
    arr = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 4))
    if STATE.img_mode in ("", "buffer"):
        try:
            buf = gpu.types.Buffer("UBYTE", (h, w, 4), arr)
            tex = gpu.types.GPUTexture((w, h), format="RGBA8", data=buf)
            if STATE.img_mode == "":
                STATE.img_mode = "buffer"
                print("[scan_live] feed via gpu.types.Buffer")
            return tex
        except Exception as exc:
            if STATE.img_mode == "buffer":
                raise
            print("[scan_live] buffer path failed:", exc)
            STATE.img_mode = "image"
    # fallback: an image datablock shares its texture with the GPU
    img = STATE.img
    if img is None or tuple(img.size) != (w, h):
        img = bpy.data.images.new("scan_live_feed", w, h, alpha=True)
        img.colorspace_settings.name = "Non-Color"
        STATE.img = img
    rgba = arr.astype(np.float32) / 255.0
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    if STATE.img_mode != "image":
        STATE.img_mode = "image"
        print("[scan_live] feed via image datablock")
    return gpu.texture.from_image(img)


def _update_img():
    """Pull the newest camera frame into a GPU texture."""
    if STATE.img_mapping is None:
        return False
    try:
        got = _read_img(STATE.img_mapping.buf)
    except Exception as exc:
        STATE.error = f"camera feed: {exc}"
        _drop_img()
        return False
    if got is None:
        return False
    seq, w, h, data = got
    if seq == STATE.img_seq:
        return False
    try:
        STATE.img_tex = _feed_texture(w, h, data)
        STATE.img_w = w
        STATE.img_h = h
        STATE.img_seq = seq
        return True
    except Exception:
        STATE.error = traceback.format_exc(limit=2)
        print("[scan_live] feed texture:", STATE.error)
        return False


_FEED_SHADER = None
_FEED_DBG = [0.0, 0]
_QUAD_FMT = None
_DIST_SHADER = None


def _quad_batch(x0, y0, x1, y1):
    global _QUAD_FMT
    if _QUAD_FMT is None:
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
        _QUAD_FMT = fmt
    vbuf = gpu.types.GPUVertBuf(_QUAD_FMT, 4)
    vbuf.attr_fill("pos", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return gpu.types.GPUBatch(type="TRI_FAN", buf=vbuf)


def _draw_distance():
    """Vertical distance bar, drawn like the tracking overlay."""
    st = STATE.dist_state
    if st < 0 or st > 5:
        return
    global _DIST_SHADER
    try:
        if _DIST_SHADER is None:
            _DIST_SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader = _DIST_SHADER
        x0, w = 30.0, 14.0
        y0, seg = 116.0, 34.0
        colors = [(0.95, 0.35, 0.25, 1.0), (0.95, 0.80, 0.25, 1.0),
                  (0.25, 0.90, 0.35, 1.0), (0.95, 0.80, 0.25, 1.0),
                  (0.95, 0.35, 0.25, 1.0), (0.5, 0.5, 0.5, 1.0)]
        gpu.state.blend_set("ALPHA")
        # background
        shader.bind()
        shader.uniform_float("color", (0.07, 0.07, 0.08, 0.75))
        _quad_batch(x0, y0, x0 + w, y0 + 5 * seg).draw(shader)
        # active segment
        idx = st if st < 5 else 4
        shader.bind()
        shader.uniform_float("color", colors[idx])
        _quad_batch(x0 + 2, y0 + idx * seg + 2,
                    x0 + w - 2, y0 + (idx + 1) * seg - 2).draw(shader)
        gpu.state.blend_set("NONE")
        # label
        import blf
        names = ["MOVE FURTHER", "GOOD", "OPTIMAL", "GOOD", "MOVE CLOSER", "--"]
        label = "distance: " + names[st]
        if STATE.dist_value:
            label += f"  {STATE.dist_value / 10.0:.0f} cm"
        blf.size(0, 15)
        blf.color(0, 0.85, 0.85, 0.85, 1.0)
        blf.position(0, x0 + w + 10, y0 + 5 * seg / 2 - 7, 0)
        blf.draw(0, label)
    except Exception:
        pass


def _draw_feed():
    """Camera feed as a picture-in-picture in the viewport corner."""
    tex = STATE.img_tex
    if tex is None:
        return
    if not _feed_wanted():
        return
    global _FEED_SHADER
    try:
        if _FEED_SHADER is None:
            for name in ("IMAGE", "IMAGE_COLOR", "2D_IMAGE"):
                try:
                    _FEED_SHADER = gpu.shader.from_builtin(name)
                    break
                except Exception:
                    continue
            if _FEED_SHADER is None:
                raise RuntimeError("no image shader builtin found")
        region = bpy.context.region
        if region is None:
            return
        w = min(320.0, region.width * 0.32)
        h = w * (STATE.img_h / max(1, STATE.img_w))
        margin = 18.0
        x1, y0 = region.width - margin, margin
        x0, y1 = x1 - w, y0 + h
        verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
        fmt.attr_add(id="texCoord", comp_type="F32", len=2, fetch_mode="FLOAT")
        vbuf = gpu.types.GPUVertBuf(fmt, 4)
        vbuf.attr_fill("pos", verts)
        vbuf.attr_fill("texCoord", uvs)
        batch = gpu.types.GPUBatch(type="TRI_FAN", buf=vbuf)
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        _FEED_SHADER.bind()
        _FEED_SHADER.uniform_sampler("image", tex)
        batch.draw(_FEED_SHADER)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.blend_set("NONE")
        if _FEED_DBG[1] < 2:
            _FEED_DBG[1] += 1
            print(f"[scan_live] feed drawn {int(w)}x{int(h)} at ({int(x0)},{int(y0)}) "
                  f"region={region.width}x{region.height} tex={STATE.img_w}x{STATE.img_h}")
    except Exception:
        if _FEED_DBG[1] >= 0:
            _FEED_DBG[1] = -1000
            print("[scan_live] feed draw failed:", traceback.format_exc(limit=3))


def _attach_raw(now):
    if STATE.raw_reader is not None:
        return True
    if now < STATE.raw_retry_at:
        return False
    STATE.raw_retry_at = now + 2.0
    try:
        STATE.raw_mapping = Mapping(DEFAULT_RAW_SHM)
        STATE.raw_reader = ReaderThread(STATE.raw_mapping)
        STATE.raw_reader.start()
        STATE.raw_last = now        # give the first frame 2 s to arrive
        STATE.raw_error = ""
        return True
    except Exception as exc:
        STATE.raw_mapping = None
        STATE.raw_reader = None
        STATE.raw_error = f"raw feed: {exc}"
        return False


def _drop_raw():
    if STATE.raw_reader is not None:
        STATE.raw_reader.stop.set()
    if STATE.raw_mapping is not None:
        STATE.raw_mapping.close()
    STATE.raw_reader = None
    STATE.raw_mapping = None
    STATE.raw_batch = None
    STATE.raw_points = 0


def _level_from_cloud(xyz):
    """Rotation that makes the dominant plane of a point set horizontal."""
    p = np.asarray(xyz, dtype=np.float64)
    n = len(p)
    if n > 8000:
        p = p[:: max(1, n // 8000)]
    if len(p) < 100:
        return None
    q = p - p.mean(axis=0)
    cov = (q.T @ q) / float(len(q))
    w, v = np.linalg.eigh(cov)
    nrm = v[:, 0]                      # smallest variance = plane normal
    ln = float(np.linalg.norm(nrm))
    if ln <= 1e-12:
        return None
    nrm /= ln
    if nrm[2] < 0.0:
        nrm = -nrm
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(nrm, z)
    s = float(np.linalg.norm(axis))
    cth = float(np.dot(nrm, z))
    if s < 1e-8:
        r = np.eye(3) if cth > 0.0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        kx = np.array([[0.0, -k[2], k[1]],
                       [k[2], 0.0, -k[0]],
                       [-k[1], k[0], 0.0]])
        r = np.eye(3) + s * kx + (1.0 - cth) * (kx @ kx)
    from mathutils import Matrix
    m = np.eye(4)
    m[:3, :3] = r
    return Matrix([tuple(float(x) for x in row) for row in m])


def _try_auto_level(now):
    if not STATE.auto_level or now < STATE.auto_level_at:
        return
    xyz = STATE.last_xyz
    if xyz is None or len(xyz) < 800:
        if now > STATE.auto_level_at + 8.0:
            STATE.auto_level = False      # give up if nothing is arriving
        return
    m = _level_from_cloud(xyz)
    if m is None:
        return
    STATE.level = m
    STATE.auto_level = False
    print("[scan_live] auto-levelled on the first scanned surface")
    try:
        for area in bpy.context.window.screen.areas if bpy.context.window else []:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    except Exception:
        pass


def _tick():
    global _reconnect_at, _last_tag
    now = time.time()
    if now - _last_tag > 0.5:          # keep the panel's fusion state fresh
        _last_tag = now
        try:
            for area in bpy.context.window.screen.areas if bpy.context.window else []:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        except Exception:
            pass
    if STATE.reader is not None:
        frame = STATE.reader.take()
        if frame is not None:
            try:
                t0 = time.perf_counter()
                made = _make_batch(frame)
                if made is not None:
                    STATE.batch, shown = made
                    STATE.points = shown
                else:
                    STATE.batch = None
                    STATE.points = 0
                STATE.ms = (time.perf_counter() - t0) * 1000.0
                STATE.seq = frame.seq
                STATE.frames += 1
                STATE.track = getattr(frame, "flags", 0) & 0xFF
                STATE.markers = (getattr(frame, "flags", 0) >> 8) & 0xFF
                try:
                    hf = read_header(STATE.mapping.buf)["flags"]
                    STATE.dist_state = hf & 0xFF
                    STATE.dist_value = (hf >> 8) & 0xFFFF
                except Exception:
                    pass
                if getattr(frame, "pose", None):
                    _update_scanner_camera(frame.pose)
                now = time.time()
                if now - STATE.last_t >= 1.0:
                    STATE.fps = STATE.frames / (now - STATE.last_t)
                    STATE.frames = 0
                    STATE.last_t = now
                for area in bpy.context.window.screen.areas if bpy.context.window else []:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
            except Exception:
                STATE.error = traceback.format_exc(limit=2)
        if STATE.reader is not None and STATE.reader.error:
            # relay restarted or unregistered: drop the dead mapping, retry below
            STATE.error = STATE.reader.error
            _disconnect()
    elif STATE.connected:
        # keep trying to attach while the panel says connected, so a relay
        # restart does not require pressing Connect again
        now = time.time()
        if now >= _reconnect_at:
            _reconnect_at = now + 2.0
            try:
                STATE.mapping = Mapping(STATE.name)
                STATE.reader = ReaderThread(STATE.mapping)
                STATE.reader.start()
                STATE.error = ""
                STATE.last_t = now
            except Exception as exc:
                STATE.error = f"waiting for {STATE.name}: {exc}"

    # raw feed: the scanner's own per-frame cloud, transformed by its pose
    now = time.time()
    if _view_wants_raw():
        if _attach_raw(now):
            rframe = STATE.raw_reader.take()
            if rframe is not None:
                STATE.raw_last = now
                try:
                    made = _make_batch(rframe, pose=getattr(rframe, "pose", None))
                    if made is not None:
                        STATE.raw_batch, STATE.raw_points = made
                    else:
                        STATE.raw_batch = None
                        STATE.raw_points = 0
                    for area in bpy.context.window.screen.areas if bpy.context.window else []:
                        if area.type == "VIEW_3D":
                            area.tag_redraw()
                except Exception:
                    STATE.error = traceback.format_exc(limit=2)
            if STATE.raw_reader is not None and STATE.raw_reader.error:
                STATE.raw_error = STATE.raw_reader.error
                _drop_raw()
            elif STATE.raw_last and now - STATE.raw_last > 2.0:
                # host restarted or paused: the mapping we hold is dead/stale
                _drop_raw()
    elif STATE.raw_batch is not None:
        STATE.raw_batch = None
        STATE.raw_points = 0

    _try_auto_level(now)

    # camera feed: picture-in-picture from the scanner's colour camera
    if _feed_wanted():
        if _attach_img(now) and _update_img():
            for area in bpy.context.window.screen.areas if bpy.context.window else []:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    elif STATE.img_tex is not None:
        STATE.img_tex = None
    return 0.02


def _disconnect():
    if STATE.reader is not None:
        STATE.reader.stop.set()
        STATE.reader = None
    if STATE.mapping is not None:
        STATE.mapping.close()
        STATE.mapping = None
    _drop_raw()
    _drop_img()
    STATE.batch = None
    STATE.vbuf = None
    STATE.seq = 0
    STATE.points = 0
    STATE.fps = 0.0


class SCANLIVE_OT_connect(bpy.types.Operator):
    bl_idname = "scanlive.connect"
    bl_label = "Connect"
    bl_description = "Attach to the scanhost shared-memory stream"

    def execute(self, context):
        _disconnect()
        name = context.scene.scanlive_shm or DEFAULT_SHM
        try:
            STATE.mapping = Mapping(name)
            STATE.reader = ReaderThread(STATE.mapping)
            STATE.reader.start()
            STATE.error = ""
            STATE.last_t = time.time()
            STATE.connected = True
            STATE.name = name
            context.scene.scanlive_connected = True
            self.report({"INFO"}, f"attached to {name}")
        except Exception as exc:
            STATE.error = str(exc)
            self.report({"ERROR"}, f"cannot attach to {name}: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_disconnect(bpy.types.Operator):
    bl_idname = "scanlive.disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        STATE.connected = False
        _disconnect()
        context.scene.scanlive_connected = False
        return {"FINISHED"}


class SCANLIVE_OT_frame(bpy.types.Operator):
    bl_idname = "scanlive.frame"
    bl_label = "Frame Cloud"
    bl_description = "Move the viewport to the last cloud"

    def execute(self, context):
        if STATE.reader is None:
            return {"CANCELLED"}
        # use the most recent known bounds from the reader's last frame
        frame = None
        with STATE.reader.lock:
            if STATE.reader.latest is not None:
                frame = STATE.reader.latest
        if frame is None:
            return {"CANCELLED"}
        center = tuple((frame.vmin[i] + frame.vmax[i]) * 0.5 for i in range(3))
        size = max(frame.vmax[i] - frame.vmin[i] for i in range(3))
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                r3d = area.spaces.active.region_3d
                r3d.view_location = center
                r3d.view_distance = max(0.2, size * 2.2)
                area.tag_redraw()
                break
        return {"FINISHED"}


def _post_host_cmd(cmd):
    """Ask the relay to write a command for the standalone host."""
    import json
    import urllib.request
    base = (bpy.context.scene.scanlive_relay or "http://127.0.0.1:8080").rstrip("/")
    data = json.dumps({"cmd": cmd}).encode()
    req = urllib.request.Request(base + "/hostcmd", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as resp:
        return resp.read().decode()


def _settings_payload(sc):
    return {
        "depth_min": int(sc.scanlive_depth_min),
        "depth_max": int(sc.scanlive_depth_max),
        "ir_exp": int(sc.scanlive_ir_exp),
        "laser": int(sc.scanlive_laser),
        "fill": 1 if sc.scanlive_fill_light else 0,
        "voxel": float(sc.scanlive_voxel),
        "accuracy": 0 if sc.scanlive_accuracy == "FAST" else 1,
        "fov": 0 if sc.scanlive_fov == "NORMAL" else 1,
        "fuse": {"GEOMETRY": 0, "RGBD": 1, "MARKERLESS": 3}[sc.scanlive_fuse],
        "scan_type": 0,
        "opt_voxel": float(sc.scanlive_fusion_voxel),
        "close_mesh": 1 if sc.scanlive_close_mesh else 0,
        "fill_mm": int(sc.scanlive_fill_mm),
        "smooth": {"NONE": 0, "LOW": 1, "MEDIUM": 2,
                   "HIGH": 3}[sc.scanlive_smooth],
        "tris": int(sc.scanlive_max_tris),
        "mesh_out": 1 if sc.scanlive_mesh_output == "PROCESSED" else 0,
    }


def _send_settings(sc):
    """POST the panel settings to the host (best effort from the operators)."""
    import json
    import urllib.request
    base = (sc.scanlive_relay or "http://127.0.0.1:8080").rstrip("/")
    data = json.dumps(_settings_payload(sc)).encode()
    req = urllib.request.Request(base + "/hostsettings", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as resp:
        resp.read()
    _save_settings()


class SCANLIVE_OT_apply_settings(bpy.types.Operator):
    bl_idname = "scanlive.apply_settings"
    bl_label = "Apply settings"
    bl_description = "Send the scan settings to the standalone host"

    def execute(self, context):
        try:
            _send_settings(context.scene)
            self.report({"INFO"}, "settings sent")
        except Exception as exc:
            self.report({"ERROR"}, f"settings failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_host_finish(bpy.types.Operator):
    bl_idname = "scanlive.host_finish"
    bl_label = "Finish & Fuse"
    bl_description = "Stop the scan in the host, fuse, and publish the mesh"

    def execute(self, context):
        try:
            _post_host_cmd("finish")
            self.report({"INFO"}, "host: finish + fuse")
        except Exception as exc:
            self.report({"ERROR"}, f"host finish failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_use_scanner_cam(bpy.types.Operator):
    bl_idname = "scanlive.use_scanner_cam"
    bl_label = "Scanner view"
    bl_description = "Use the scanner's moving pose as the scene camera and look through it"

    def execute(self, context):
        obj = _SCANNER["obj"] or bpy.data.objects.get("scan_scanner")
        if obj is None:
            self.report({"ERROR"}, "no scan_scanner camera yet (connect and scan first)")
            return {"CANCELLED"}
        context.scene.camera = obj
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                try:
                    with context.temp_override(area=area, region=area.regions[-1]):
                        bpy.ops.view3d.view_camera()
                except Exception:
                    pass
        return {"FINISHED"}


class SCANLIVE_OT_host_start(bpy.types.Operator):
    bl_idname = "scanlive.host_start"
    bl_label = "Host Start"
    bl_description = "Start/resume scanning in the standalone host"

    def execute(self, context):
        try:
            _send_settings(context.scene)   # settings must land before we start
        except Exception:
            pass
        try:
            _post_host_cmd("start")
            self.report({"INFO"}, "host: start")
        except Exception as exc:
            self.report({"ERROR"}, f"host start failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_host_stop(bpy.types.Operator):
    bl_idname = "scanlive.host_stop"
    bl_label = "Host Stop"
    bl_description = "Pause scanning in the standalone host"

    def execute(self, context):
        try:
            _post_host_cmd("stop")
            self.report({"INFO"}, "host: stop")
        except Exception as exc:
            self.report({"ERROR"}, f"host stop failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_host_reset(bpy.types.Operator):
    bl_idname = "scanlive.host_reset"
    bl_label = "New Scan"
    bl_description = "Discard the model and start a fresh scan in the host"

    def execute(self, context):
        try:
            _send_settings(context.scene)   # mode settings apply at scan creation
        except Exception:
            pass
        try:
            _post_host_cmd("reset")
            self.report({"INFO"}, "host: new scan")
        except Exception as exc:
            self.report({"ERROR"}, f"host reset failed: {exc}")
            return {"CANCELLED"}
        # a new scan means a new world frame: drop the old orientation and
        # re-level automatically once there is enough geometry
        STATE.level = None
        STATE.last_xyz = None
        STATE.auto_level = False
        try:
            sc = context.scene
            if getattr(sc, "scanlive_autolevel", True):
                STATE.auto_level = True
                STATE.auto_level_at = time.time() + 1.2
        except Exception:
            pass
        return {"FINISHED"}


def _post_cmd(cmd):
    """Ask the relay to forward a control command to the scan agent."""
    import json
    import urllib.request
    base = (bpy.context.scene.scanlive_relay or "http://127.0.0.1:8080").rstrip("/")
    data = json.dumps({"type": "cmd", "cmd": cmd}).encode()
    req = urllib.request.Request(base + "/cmd", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as resp:
        return resp.read().decode()


class SCANLIVE_OT_scan_start(bpy.types.Operator):
    bl_idname = "scanlive.scan_start"
    bl_label = "Start / Resume"
    bl_description = "Resume scanning in CrealityScan"

    def execute(self, context):
        try:
            _post_cmd("start")
            self.report({"INFO"}, "start sent")
        except Exception as exc:
            self.report({"ERROR"}, f"start failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_scan_pause(bpy.types.Operator):
    bl_idname = "scanlive.scan_pause"
    bl_label = "Pause"
    bl_description = "Pause the scan in CrealityScan"

    def execute(self, context):
        try:
            _post_cmd("pause")
            self.report({"INFO"}, "pause sent")
        except Exception as exc:
            self.report({"ERROR"}, f"pause failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_scan_finish(bpy.types.Operator):
    bl_idname = "scanlive.scan_finish"
    bl_label = "Finish Scan"
    bl_description = "Finish/stop the scan in CrealityScan"

    def execute(self, context):
        try:
            _post_cmd("stop")
            self.report({"INFO"}, "finish sent")
        except Exception as exc:
            self.report({"ERROR"}, f"finish failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_scan_fuse(bpy.types.Operator):
    bl_idname = "scanlive.scan_fuse"
    bl_label = "Fusion"
    bl_description = "Run CrealityScan fusion on the current scan"

    def execute(self, context):
        try:
            _post_cmd("fuse")
            self.report({"INFO"}, "fusion sent")
        except Exception as exc:
            self.report({"ERROR"}, f"fusion failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SCANLIVE_OT_align3(bpy.types.Operator):
    bl_idname = "scanlive.align3"
    bl_label = "Align to 3 points"
    bl_description = ("With 3 vertices selected in Edit Mode: make their plane "
                      "horizontal and put their centre on the origin")

    @classmethod
    def poll(cls, context):
        obj = context.edit_object or context.object
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        from mathutils import Matrix, Vector
        obj = context.edit_object or context.object
        if obj is None or obj.type != "MESH":
            self.report({"WARNING"}, "select 3 vertices on a mesh in Edit Mode")
            return {"CANCELLED"}
        sel = [v for v in obj.data.vertices if v.select]
        if len(sel) < 3:
            self.report({"WARNING"}, f"select 3 vertices (found {len(sel)})")
            return {"CANCELLED"}
        try:
            mw = obj.matrix_world
            p1, p2, p3 = (mw @ v.co for v in sel[:3])
            n = (p2 - p1).cross(p3 - p1)
            if n.length < 1e-9:
                raise ValueError("the 3 points are collinear")
            n.normalize()
            if n.z < 0.0:
                n = -n
            centre = (p1 + p2 + p3) / 3.0
            q = n.rotation_difference(Vector((0.0, 0.0, 1.0)))
            rot = q.to_matrix().to_4x4()
            m = Matrix.Translation(-(rot @ centre)) @ rot

            if mw == Matrix.Identity(4):
                obj.data.transform(m)          # world == local, bake it
            else:
                obj.matrix_world = m @ mw
            obj.data.update()
            STATE.level = (m @ STATE.level) if STATE.level else m
            for area in bpy.context.window.screen.areas if bpy.context.window else []:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
            self.report({"INFO"}, "aligned: plane horizontal, centre at origin")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"align failed: {exc}")
            return {"CANCELLED"}


class SCANLIVE_OT_fill_holes(bpy.types.Operator):
    bl_idname = "scanlive.fill_holes"
    bl_label = "Fill holes"
    bl_description = "Fill boundary holes on the fused mesh with bmesh"

    def execute(self, context):
        import bmesh
        obj = bpy.data.objects.get("scan_fused") or context.object
        if obj is None or obj.type != "MESH":
            self.report({"WARNING"}, "no mesh to fill")
            return {"CANCELLED"}
        me = obj.data
        bm = bmesh.new()
        try:
            bm.from_mesh(me)
            boundary = [e for e in bm.edges if len(e.link_faces) == 1]
            if not boundary:
                self.report({"INFO"}, "no open boundaries")
                return {"CANCELLED"}
            n_edges = len(boundary)
            # count the loops so the report says how many holes
            seen = set()
            loops = 0
            for e in boundary:
                if e in seen:
                    continue
                loops += 1
                stack = [e]
                while stack:
                    cur = stack.pop()
                    if cur in seen:
                        continue
                    seen.add(cur)
                    for v in cur.verts:
                        for nxt in v.link_edges:
                            if nxt in boundary and nxt not in seen:
                                stack.append(nxt)
            bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
            bm.to_mesh(me)
            me.update()
            self.report({"INFO"}, f"filled {loops} hole(s), {n_edges} boundary edges")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"fill failed: {exc}")
            return {"CANCELLED"}
        finally:
            bm.free()


class SCANLIVE_OT_level(bpy.types.Operator):
    bl_idname = "scanlive.level"
    bl_label = "Level scan"
    bl_description = ("Rotate the scan so its largest flat surface is horizontal "
                      "(uses the fused mesh)")

    def execute(self, context):
        obj = bpy.data.objects.get("scan_fused")
        if obj is None or obj.type != "MESH" or len(obj.data.polygons) == 0:
            self.report({"WARNING"}, "fuse a scan first")
            return {"CANCELLED"}
        try:
            from mathutils import Vector, Matrix
            me = obj.data
            n = len(me.polygons)
            nrm = np.empty(n * 3, dtype=np.float32)
            area = np.empty(n, dtype=np.float32)
            me.polygons.foreach_get("normal", nrm)
            me.polygons.foreach_get("area", area)
            nrm = nrm.reshape(n, 3)

            # area-weighted vote for the dominant face direction
            key = np.round(nrm, 1)
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
            weight = np.bincount(inv, weights=area, minlength=len(uniq))
            best = int(np.argmax(weight))
            sel = inv == best
            v = (nrm[sel] * area[sel, None]).sum(axis=0)
            ln = float(np.linalg.norm(v))
            if ln <= 0.0:
                raise ValueError("degenerate normals")
            v /= ln
            if v[2] < 0.0:            # never flip the scan upside down
                v = -v
            q = Vector((float(v[0]), float(v[1]), float(v[2]))).rotation_difference(
                Vector((0.0, 0.0, 1.0)))
            m = q.to_matrix().to_4x4()
            STATE.level = (m @ STATE.level) if STATE.level else m
            obj.data.transform(m)
            obj.data.update()
            for area_ in bpy.context.window.screen.areas if bpy.context.window else []:
                if area_.type == "VIEW_3D":
                    area_.tag_redraw()
            self.report({"INFO"}, "levelled on the dominant surface")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"level failed: {exc}")
            return {"CANCELLED"}


class SCANLIVE_OT_mesh_import(bpy.types.Operator):
    bl_idname = "scanlive.mesh_import"
    bl_label = "Import fused mesh"
    bl_description = "Import the latest fused mesh from the relay"

    def execute(self, context):
        path = _AGENT.get("mesh")
        if not path:
            try:
                import json
                import urllib.request
                base = (context.scene.scanlive_relay or "http://127.0.0.1:8080").rstrip("/")
                with urllib.request.urlopen(base + "/status", timeout=0.6) as resp:
                    path = json.loads(resp.read().decode() or "{}").get("mesh_obj")
                _AGENT["mesh"] = path
            except Exception as exc:
                self.report({"ERROR"}, f"no mesh path: {exc}")
                return {"CANCELLED"}
        if not path:
            self.report({"ERROR"}, "relay has no mesh yet")
            return {"CANCELLED"}
        if not _import_fused(path):
            self.report({"ERROR"}, "import failed (see console)")
            return {"CANCELLED"}
        return {"FINISHED"}


_AGENT = {"text": "agent: ?", "mesh": None, "mesh_mtime": 0.0}
_IMPORT = {"mtime": None, "pending": None}


def _fast_import(path):
    """Build the mesh from mesh_raw.npz next to the obj (much faster than OBJ)."""
    import os
    import numpy as np
    npz = os.path.join(os.path.dirname(path), "mesh_raw.npz")
    if not os.path.exists(npz):
        return False
    data = np.load(npz)
    v = np.ascontiguousarray(data["v"][:, :3], dtype=np.float32)
    idx = np.ascontiguousarray(data["idx"], dtype=np.int32).reshape(-1)
    n, m = len(v), len(idx)
    if n == 0 or m == 0 or m % 3:
        return False
    me = bpy.data.meshes.new("scan_fused")
    me.vertices.add(n)
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(m)
    me.loops.foreach_set("vertex_index", idx)
    me.polygons.add(m // 3)
    me.polygons.foreach_set("loop_start", np.arange(0, m, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(m // 3, 3, dtype=np.int32))
    me.update(calc_edges=False)
    ob = bpy.data.objects.new("scan_fused", me)
    scene = getattr(bpy.context, "scene", None) or bpy.data.scenes[0]
    scene.collection.objects.link(ob)
    print(f"[scan_live] imported fused mesh: {n} verts / {m // 3} tris (npz)")
    return True


def _import_fused(path):
    """Import the fused mesh as 'scan_fused', replacing the previous one."""
    old = bpy.data.objects.get("scan_fused")
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    ok = False
    try:
        if _fast_import(path):
            ok = True
    except Exception as exc:
        print(f"[scan_live] fast import failed ({exc}), falling back to OBJ")
    if not ok:
        try:
            before = set(bpy.data.objects)
            bpy.ops.wm.obj_import(filepath=path)
            fresh = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            for obj in fresh:
                obj.name = "scan_fused"
            print(f"[scan_live] imported fused mesh: {len(fresh)} object(s) from {path}")
            ok = True
        except Exception as exc:
            print(f"[scan_live] fused import failed: {exc}")
    if ok:
        obj = bpy.data.objects.get("scan_fused")
        if obj is not None and obj.type == "MESH":
            try:
                obj.data.transform(_display_matrix())
                obj.data.update()
            except Exception as exc:
                print(f"[scan_live] mesh orientation fix failed: {exc}")
    return ok


def _do_import(path):
    _IMPORT["pending"] = None
    try:
        ok = _import_fused(path)
        _AGENT["text"] = ("agent: fused mesh imported" if ok
                          else "agent: fused import failed (see console)")
        print(f"[scan_live] auto-import {'ok' if ok else 'FAILED'}: {path}")
    except Exception as exc:
        print(f"[scan_live] auto-import raised: {exc}")
        _AGENT["text"] = "agent: fused import failed (see console)"
    return None


def _poll_agent():
    """Mirror the bridge agent's state into the panel and auto-import the
    fused mesh when the relay rewrites it."""
    import json
    import urllib.request
    try:
        sc = getattr(bpy.context, "scene", None)
        base = ((getattr(sc, "scanlive_relay", None) if sc else None)
                or "http://127.0.0.1:8080").rstrip("/")
        with urllib.request.urlopen(base + "/status", timeout=0.4) as resp:
            st = json.loads(resp.read().decode() or "{}")
        parts = [f"inst={'y' if st.get('instance') else 'n'}",
                 f"scan={'y' if st.get('scan') else 'n'}",
                 f"state={st.get('state') or '?'}"]
        if st.get("running"):
            pct = max(0, min(100, int(round(100 * float(st.get("progress") or 0)))))
            parts.append(f"fusion {pct}%")
        else:
            fuse = st.get("fuse") or {}
            if fuse.get("rc") is not None:
                parts.append(f"fuse rc=0x{int(fuse['rc']) & 0xffffffff:x}")
        if not st.get("scan"):
            parts.append("open the scan view")
        hs = st.get("host_state") or ""
        if hs.startswith("resetting") or hs.startswith("reset failed"):
            STATE.batch = None
            STATE.points = 0
            STATE.seq = 0
        _AGENT["text"] = (f"host: {hs}" if hs
                          else "agent: " + "  ".join(parts))

        path = st.get("mesh_obj")
        mtime = float(st.get("mesh_mtime") or 0.0)
        if path:
            _AGENT["mesh"] = path
            _AGENT["mesh_mtime"] = mtime
        if path and mtime:
            first = _IMPORT["mtime"] is None
            changed = mtime != _IMPORT["mtime"]
            _IMPORT["mtime"] = mtime
            if _IMPORT["pending"] and time.time() - _IMPORT.get("pending_at", 0) > 30:
                _IMPORT["pending"] = None
            fuse = st.get("fuse") or {}
            fts = float(fuse.get("ts") or 0) / 1000.0
            recent = (float(fuse.get("rc") or -1) == 0.0 and fts > 0
                      and (time.time() - fts) < 900 and mtime >= fts - 2)
            fresh = (time.time() - mtime) < 120   # e.g. written by the host
            if changed and (recent or fresh) and getattr(sc, "scanlive_auto_import", True):
                tri = 0
                info = _mesh_info()
                if info is not None:
                    tri = info[2] // 3
                _AGENT["text"] = (f"agent: importing fused mesh"
                                  + (f" ({tri:,} tris)" if tri else "") +
                                  ", blender will pause a moment...")
                print(f"[scan_live] auto-import scheduled: {path}")
                if not _IMPORT["pending"]:
                    bpy.app.timers.register(lambda p=path: _do_import(p),
                                            first_interval=0.25)
                    _IMPORT["pending"] = path
                    _IMPORT["pending_at"] = time.time()
            elif changed:
                print("[scan_live] new mesh written but no recent fusion; "
                      "skipping auto-import")
    except Exception:
        _AGENT["text"] = "agent: offline"
    return 1.0


class SCANLIVE_PT_panel(bpy.types.Panel):
    bl_label = "Scan Live"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Scan Live"

    def draw(self, context):
        lay = self.layout
        sc = context.scene
        row = lay.row(align=True)
        row.operator("scanlive.connect", icon="PLAY")
        row.operator("scanlive.disconnect", icon="PAUSE")
        lay.prop(sc, "scanlive_shm", text="Mapping")
        lay.prop(sc, "scanlive_view", text="View")
        lay.prop(sc, "scanlive_feed", text="Camera feed")
        lay.prop(sc, "scanlive_autolevel", text="Auto level at scan start")

        st = lay.box()
        st.label(text="Scan settings")
        st.prop(sc, "scanlive_voxel", text="Voxel size")
        st.prop(sc, "scanlive_fusion_voxel", text="Fusion voxel")
        row = st.row(align=True)
        row.prop(sc, "scanlive_accuracy", text="")
        row.prop(sc, "scanlive_fov", text="")
        st.prop(sc, "scanlive_fuse", text="Fuse mode")
        row = st.row(align=True)
        row.prop(sc, "scanlive_depth_min", text="Near")
        row.prop(sc, "scanlive_depth_max", text="Far")
        row = st.row(align=True)
        row.prop(sc, "scanlive_ir_exp", text="IR exp")
        row.prop(sc, "scanlive_laser", text="Laser")
        st.prop(sc, "scanlive_fill_light", text="Fill light")
        st.operator("scanlive.apply_settings", icon="CHECKMARK")

        scan = lay.box()
        scan.label(text="Scan")
        hrow = scan.row(align=True)
        hrow.operator("scanlive.host_start", icon="PLAY")
        hrow.operator("scanlive.host_stop", icon="PAUSE")
        hrow.operator("scanlive.host_reset", icon="FILE_REFRESH")
        scan.operator("scanlive.host_finish", icon="MOD_REMESH")
        scan.operator("scanlive.use_scanner_cam", icon="CAMERA_DATA")

        mesh = lay.box()
        mesh.label(text="Mesh")
        mesh.operator("scanlive.mesh_import", icon="IMPORT")
        mesh.operator("scanlive.level", icon="ORIENTATION_GLOBAL")
        mesh.operator("scanlive.align3", icon="SNAP_ON")
        mesh.operator("scanlive.fill_holes", icon="MOD_REMESH")
        mesh.prop(sc, "scanlive_auto_import", text="Auto-import fused mesh")
        info = _mesh_info()
        if info is not None:
            _state, vcnt, icnt = info
            if icnt:
                mesh.label(text=f"mesh: {icnt // 3:,} tris", icon="MESH_DATA")
            else:
                mesh.label(text="mesh: none yet")

        col = lay.column(align=True)
        col.label(text=_AGENT["text"], icon="INFO")
        if STATE.track:
            code = STATE.track - 1
            names = {0: "OK", 1: "LOST", 2: "ambiguous", 3: "few points",
                     4: "textureless", 5: "markerless", 6: "too fast"}
            col.label(text=f"tracking: {names.get(code, code)}",
                      icon="CHECKMARK" if code == 0 else "ERROR")
        else:
            col.label(text="tracking: no signal", icon="QUESTION")
        col.label(text=f"points: {STATE.points:,}   {STATE.fps:.1f} fps")


class SCANLIVE_PT_mesh(bpy.types.Panel):
    bl_label = "Mesh processing"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Scan Live"
    bl_parent_id = "SCANLIVE_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        sc = context.scene
        lay.prop(sc, "scanlive_mesh_output", text="Mesh output")
        lay.prop(sc, "scanlive_close_mesh", text="Close mesh")
        lay.prop(sc, "scanlive_fill_mm", text="Fill holes up to (mm)")
        lay.prop(sc, "scanlive_smooth", text="Smooth")
        lay.prop(sc, "scanlive_max_tris", text="Max tris (0 = all)")
        lay.operator("scanlive.apply_settings", icon="CHECKMARK")
        lay.operator("scanlive.fill_holes", icon="MOD_REMESH")


class SCANLIVE_PT_debug(bpy.types.Panel):
    bl_label = "Debug info"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Scan Live"
    bl_parent_id = "SCANLIVE_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        sc = context.scene
        lay.prop(sc, "scanlive_point_size", text="Point size")
        lay.prop(sc, "scanlive_max_points", text="Max points")
        lay.prop(sc, "scanlive_relay", text="Relay")
        col = lay.column(align=True)
        col.label(text=f"linked: {'yes' if STATE.reader else 'no'}")
        col.label(text=f"seq: {STATE.seq}")
        if STATE.img_seq:
            col.label(text=f"feed: {STATE.img_w}x{STATE.img_h} seq {STATE.img_seq}",
                      icon="IMAGE_DATA")
        if STATE.raw_points:
            col.label(text=f"raw feed: {STATE.raw_points:,} pts", icon="CAMERA_DATA")
        if STATE.markers:
            col.label(text=f"markers: {STATE.markers}", icon="DRIVER")
        col.label(text=f"frame: {STATE.ms:.1f} ms")
        lay.operator("scanlive.frame", icon="VIEWZOOM")
        if STATE.error:
            box = lay.box()
            box.label(text="error", icon="ERROR")
            for line in STATE.error.splitlines()[-4:]:
                box.label(text=line[:80])


classes = (SCANLIVE_OT_connect, SCANLIVE_OT_disconnect,
           SCANLIVE_OT_frame, SCANLIVE_OT_scan_start, SCANLIVE_OT_scan_pause,
           SCANLIVE_OT_scan_fuse, SCANLIVE_OT_scan_finish, SCANLIVE_OT_mesh_import, SCANLIVE_OT_host_start, SCANLIVE_OT_host_stop, SCANLIVE_OT_host_reset, SCANLIVE_OT_host_finish, SCANLIVE_OT_use_scanner_cam, SCANLIVE_OT_apply_settings, SCANLIVE_OT_level, SCANLIVE_OT_align3, SCANLIVE_OT_fill_holes,
           SCANLIVE_PT_panel, SCANLIVE_PT_mesh, SCANLIVE_PT_debug)


def register():
    global _DRAW_HANDLE
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.scanlive_shm = bpy.props.StringProperty(
        name="Mapping", default=DEFAULT_SHM)
    bpy.types.Scene.scanlive_relay = bpy.props.StringProperty(
        name="Relay", default="http://127.0.0.1:8080")
    bpy.types.Scene.scanlive_point_size = bpy.props.FloatProperty(
        name="Point size", default=7.5, min=0.5, max=40.0, update=_set_point_size)
    bpy.types.Scene.scanlive_max_points = bpy.props.IntProperty(
        name="Max points", default=200_000, min=10_000, max=2_000_000,
        update=_set_max_points)
    bpy.types.Scene.scanlive_view = bpy.props.EnumProperty(
        name="View",
        items=[("SCAN", "Scan", "Accumulated scan model"),
               ("RAW", "Raw feed", "What the scanner sees right now"),
               ("BOTH", "Both", "Raw feed plus the accumulated model")],
        default="SCAN")
    bpy.types.Scene.scanlive_feed = bpy.props.BoolProperty(
        name="Camera feed", default=False,
        description="Show the scanner's colour camera in the corner")
    bpy.types.Scene.scanlive_autolevel = bpy.props.BoolProperty(
        name="Auto level at scan start", default=True,
        description="After starting a scan, make the first scanned surface horizontal")
    bpy.types.Scene.scanlive_connected = bpy.props.BoolProperty(
        name="Connected", default=False)
    bpy.types.Scene.scanlive_auto_import = bpy.props.BoolProperty(
        name="Auto-import fused mesh", default=True)
    bpy.types.Scene.scanlive_overlay = bpy.props.BoolProperty(
        name="Tracking overlay", default=True)
    bpy.types.Scene.scanlive_voxel = bpy.props.FloatProperty(
        name="Voxel size", default=0.4012, min=0.05, max=2.0, precision=4)
    bpy.types.Scene.scanlive_fusion_voxel = bpy.props.FloatProperty(
        name="Fusion voxel", default=0.4012, min=0.05, max=2.0, precision=4)
    bpy.types.Scene.scanlive_mesh_output = bpy.props.EnumProperty(
        name="Mesh output",
        items=[("PROCESSED", "Processed", "Session meshlization: close, smooth, simplify"),
               ("RAW", "Raw fusion", "The optimization mesh, untouched")],
        default="PROCESSED")
    bpy.types.Scene.scanlive_close_mesh = bpy.props.BoolProperty(
        name="Close mesh", default=True,
        description="Let the SDK close holes and make the mesh watertight")
    bpy.types.Scene.scanlive_fill_mm = bpy.props.IntProperty(
        name="Fill holes up to (mm)", default=30, min=0, max=200)
    bpy.types.Scene.scanlive_smooth = bpy.props.EnumProperty(
        name="Smooth",
        items=[("NONE", "None", ""), ("LOW", "Low", ""),
               ("MEDIUM", "Medium", ""), ("HIGH", "High", "")],
        default="LOW")
    bpy.types.Scene.scanlive_max_tris = bpy.props.IntProperty(
        name="Max tris", default=0, min=0, max=5000000,
        description="Simplify after fusion; 0 keeps everything")
    bpy.types.Scene.scanlive_accuracy = bpy.props.EnumProperty(
        name="Accuracy", items=[("FAST", "Fast", ""), ("HIGH", "High", "")],
        default="HIGH")
    bpy.types.Scene.scanlive_fov = bpy.props.EnumProperty(
        name="FOV", items=[("NORMAL", "Normal", ""), ("WIDE", "Wide", "")],
        default="NORMAL")
    bpy.types.Scene.scanlive_fuse = bpy.props.EnumProperty(
        name="Fuse mode",
        items=[("GEOMETRY", "Geometry", ""), ("RGBD", "RGB-D", ""),
               ("MARKERLESS", "Markerless", "")],
        default="RGBD")
    bpy.types.Scene.scanlive_scan_type = bpy.props.EnumProperty(
        name="Scan type",
        items=[("CLOUD_FUSED", "Cloud fused", ""),
               ("LASER_DETAILED", "Laser detailed", ""),
               ("MARKER_FRAMEWORK", "Marker framework", "")],
        default="CLOUD_FUSED")
    bpy.types.Scene.scanlive_depth_min = bpy.props.IntProperty(
        name="Near", default=150, min=50, max=3000)
    bpy.types.Scene.scanlive_depth_max = bpy.props.IntProperty(
        name="Far", default=300, min=60, max=4000)
    bpy.types.Scene.scanlive_ir_exp = bpy.props.IntProperty(
        name="IR exp", default=500, min=1, max=1000)
    bpy.types.Scene.scanlive_laser = bpy.props.IntProperty(
        name="Laser", default=500, min=1, max=1000)
    bpy.types.Scene.scanlive_fill_light = bpy.props.BoolProperty(
        name="Fill light", default=False)
    _load_settings()
    _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
        _draw, (), "WINDOW", "POST_VIEW")
    global _OVERLAY_HANDLE
    _OVERLAY_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
        _draw_overlay, (), "WINDOW", "POST_PIXEL")
    global _FEED_HANDLE
    _FEED_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
        _draw_feed, (), "WINDOW", "POST_PIXEL")
    bpy.app.timers.register(_tick, first_interval=0.05, persistent=True)
    try:
        bpy.app.timers.register(_poll_agent, first_interval=1.0, persistent=True)
    except Exception:
        pass


def unregister():
    global _DRAW_HANDLE, _OVERLAY_HANDLE
    try:
        _save_settings()
    except Exception:
        pass
    try:
        bpy.app.timers.unregister(_tick)
    except Exception:
        pass
    try:
        bpy.app.timers.unregister(_poll_agent)
    except Exception:
        pass
    _disconnect()
    STATE.connected = False
    if _DRAW_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        except Exception:
            pass
        _DRAW_HANDLE = None
    if _OVERLAY_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_OVERLAY_HANDLE, "WINDOW")
        except Exception:
            pass
        _OVERLAY_HANDLE = None
    if _FEED_HANDLE is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_FEED_HANDLE, "WINDOW")
        except Exception:
            pass
        _FEED_HANDLE = None
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    for prop in ("scanlive_shm", "scanlive_point_size", "scanlive_connected",
                 "scanlive_max_points", "scanlive_relay",
                 "scanlive_view", "scanlive_feed", "scanlive_autolevel",
                 "scanlive_close_mesh", "scanlive_fill_mm", "scanlive_smooth",
                 "scanlive_max_tris", "scanlive_mesh_output"):
        try:
            delattr(bpy.types.Scene, prop)
        except Exception:
            pass
