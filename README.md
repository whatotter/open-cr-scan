# cr ferret live scanner

a lightweight, independent host for the **"Creality CR-Scan Ferret"** that talks to the
scanner's SDK directly (`lib_orbbec_scan.dll`), plus:

- **blender addon**: live point cloud, scanner position, viewfinder,
  tracking/distance overlays, finish and fuse, mesh processing, orientation tools
- **HTTP page** - control API, fused-mesh writer, and a browser viewer for LAN (to be viewed on a phone/tablet)

crealityscan is needed to be downloaded, but not running.

```
scanner ── USB ──> standalone_host.exe ───────── shared memory ──> blender add-on
                          │                            │
                          └── shared memory ────> cloud_relay.py ── HTTP/WS ──> browser
```

## requirements

- windows, 64bit
- crealityscan (the project loads `lib_orbbec_scan.dll` from it)
- blender 5.3 (addon uses the 5.x gpu API)
- python3.12+ for the phone relay (w/ numpy, websockets, pillow)
- C compiler
  - you can download one from <https://github.com/skeeto/w64devkit>

## building

```bat
tools\w64devkit\w64devkit\bin\gcc.exe -O2 -o tools\standalone_host.exe tools\standalone_host.c -lole32
```

## initial setup

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### blender addon
copy `blender_addon\scan_live` into `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons\`

## usage

1. plug the scanner in
2. run `start_host.bat`
3. run `start_relay.bat`
4. open blender, open scan live addon
5. "connect"
6. profit

live browser viewer is hosted at `0.0.0.0:8080` for live point cloud, model view, follow, camera view and start/pause. intended for phones and tablets

## Legal

This is an interoperability project for a device you own. It loads the SDK
shipped with CrealityScan but does not redistribute it, does not bypass
activation or serial-number checks, and does not modify device firmware. Not
affiliated with or endorsed by Creality. Use at your own risk.
