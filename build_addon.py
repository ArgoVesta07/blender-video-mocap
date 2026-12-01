"""Pack addon/video_mocap into dist/video_mocap_<version>.zip, ready for Blender's Install from Disk.

Usage:  python build_addon.py
"""
import pathlib
import re
import zipfile

root = pathlib.Path(__file__).parent
src = root / "addon" / "video_mocap"
manifest = (src / "blender_manifest.toml").read_text(encoding="utf-8")
version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.M).group(1)

dist = root / "dist"
dist.mkdir(exist_ok=True)
out = dist / f"video_mocap_{version}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(src.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            z.write(f, f.relative_to(src))
print(f"Built {out}")
