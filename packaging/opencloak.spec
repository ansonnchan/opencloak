# Build with scripts/build_app.sh; makes dist/OpenCloak.app
from PyInstaller.utils.hooks import collect_all

ROOT = SPECPATH + "/.."
# MediaPipe loads native libs and graph files at runtime that static analysis misses
mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")

a = Analysis(
    [ROOT + "/packaging/launch.py"],
    pathex=[ROOT],
    binaries=mp_binaries,
    datas=mp_datas,
    hiddenimports=mp_hidden,
    # big and unused, pulled in through optional imports (mediapipe needs matplotlib, though)
    excludes=["tkinter", "jax", "torch", "tensorflow"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OpenCloak",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="OpenCloak")
app = BUNDLE(
    coll,
    name="OpenCloak.app",
    bundle_identifier="dev.opencloak.app",
    info_plist={
        # without this macOS kills the app the moment it touches the camera
        "NSCameraUsageDescription": "OpenCloak needs the camera to make you invisible.",
        "NSHighResolutionCapable": True,
    },
)
