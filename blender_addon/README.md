# blender addon

renders the live scan stream published by `tools/standalone_host.exe`:
point cloud, camera position in 3d, camera viewfinder, tracking, and distance
overlays

used with blender 5.3

## install

two methods, either install the zip:

1. zip the `scan_live` folder (the archive must have `scan_live/__init__.py`)
2. blender -> edit -> preferences -> add-ons -> "Install from Disk" -> zip you made
3. enable the `Scan Live` addon

or copy the folder to:

```
%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons\scan_live
```

## usage

1. start the host (`start_host.bat`).
2. in blender, in the viewport sidebar (on the right) open the `Scan Live` tab and press `Connect`
3. `Start` or `New Scan`, do your scan, then `Finish & Fuse`
4. wait for fusion to finsh
5. mesh auto imports, profit

## panel sections
- `Scan settings`
   - pointcloud voxel size (0.4 default)
   - fusion voxel size (0.4 default)
   - accuracy (high, fast)
   - fov (normal, wide)
   - fuse mode (geometry, rgb-d, markerless WIP)
   - near and far distance thresholds
   - IR exposure time (default 500)
   - laser strength
   - fill light
- `Scan`
   - start scan
   - stop running scan
   - new scan
   - finish and fuse
   - scanner view (set your camera to scanner's viewport)
- `Mesh`
   - import recently fused mesh
   - auto-level fused mesh to horizon
   - align 3 points of fused mesh to horizon
   - fill holes
- `Mesh processing` (hole closing, smoothing, simplify, mesh output mode)
   - output mesh to load into blender (processed, raw fusion)
   - close mesh (aka watertight)
   - fill holes up to X mm
   - smoothening
   - max poly
