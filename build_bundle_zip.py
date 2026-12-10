#!/usr/bin/env python3
import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "diagnostics_reference_bundle"
ARCHIVE = ROOT / "diagnostics_reference_bundle.zip"
STAMP = (2026, 12, 10, 0, 0, 0)

def members(folder=FOLDER):
    return sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)

def build(archive=ARCHIVE, folder=FOLDER):
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for path in members(folder):
            info = zipfile.ZipInfo(str(path.relative_to(folder.parent)).replace("\\", "/"), STAMP)
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    return archive

def stale(archive=ARCHIVE, folder=FOLDER):
    expected = {str(p.relative_to(folder.parent)).replace("\\", "/"): p.read_bytes() for p in members(folder)}
    with zipfile.ZipFile(archive) as z:
        actual = {name: z.read(name) for name in z.namelist() if not name.endswith("/")}
    return sorted(name for name in set(expected) | set(actual) if expected.get(name) != actual.get(name))

def main():
    p = argparse.ArgumentParser(description="Rebuild diagnostics_reference_bundle.zip from the folder, or check that it matches.")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        different = stale()
        print("zip matches the folder" if not different else "zip differs from the folder: " + ", ".join(different))
        return 1 if different else 0
    print("wrote", build())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
