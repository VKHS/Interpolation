#!/usr/bin/env python3
"""Apply a version-pinned, readable source overlay to a separate clean checkout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("--apply",action="store_true",help="Without this flag, only check compatibility")
    a=p.parse_args()
    repo=a.checkout.resolve()
    m=json.loads((HERE/"upstream_overlay"/"MANIFEST.json").read_text())
    if git(repo,"rev-parse","HEAD")!=m["upstream_commit"]:
        p.error("wrong upstream revision")
    if git(repo,"status","--porcelain"):
        p.error("checkout must be clean; use a separate clone")
    for path,sha in m["original_blobs"].items():
        if git(repo,"hash-object",path)!=sha:
            p.error("original source differs: "+path)
        if not (HERE/"upstream_overlay"/path).is_file():
            p.error("missing overlay file: "+path)
    if a.apply:
        for path in m["original_blobs"]:
            shutil.copyfile(HERE/"upstream_overlay"/path,repo/path)
        print(git(repo,"diff","--stat"))
    else:
        print("Original source hashes verified. Use --apply to modify the separate checkout.")
if __name__=="__main__":
    main()
