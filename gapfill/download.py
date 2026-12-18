r"""
Download the DWD station zips
-----------------------------

Fetch the hourly zips listed in ``lists/products.json`` and check them against
``lists/manifest.json`` (size and SHA-256). Usage::

    python download.py [zip_dir]

Prints ``MISMATCH <file>`` for each file that differs and exits non-zero.
"""

import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, "lists")
ZIP_DIR = os.path.join(HERE, "zips")

###############################################################################
# The files used by the gap-fill, from the product lists and the manifest.


def wanted_files():
    """Manifest entries of every station zip listed in products.json."""
    with open(os.path.join(LISTS, "products.json")) as f:
        products = json.load(f)
    with open(os.path.join(LISTS, "manifest.json")) as f:
        manifest = json.load(f)
    out = []
    for prod in products.values():
        for sid in prod["ids"]:
            prefix = f"{prod['prefix']}_{sid:05d}_"
            hits = [e for e in manifest if e["file"].startswith(prefix)]
            if len(hits) != 1:
                raise ValueError(f"{len(hits)} manifest entries for {prefix}")
            out.append(hits[0])
    return out


###############################################################################
# Fetch missing files and verify size and checksum.


def sha256(path):
    """SHA-256 hex digest of the file at `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(zip_dir, entries):
    """File names of `entries` that are missing or differ in size or SHA-256 in `zip_dir`."""
    bad = []
    for e in entries:
        path = os.path.join(zip_dir, e["file"])
        if not os.path.exists(path) or os.path.getsize(path) != e["bytes"]:
            bad.append(e["file"])
        elif sha256(path) != e["sha256"]:
            bad.append(e["file"])
    return bad


def fetch(entry, zip_dir):
    """Download the zip of manifest `entry` into `zip_dir`."""
    with urllib.request.urlopen(entry["url"], timeout=120) as r:
        data = r.read()
    path = os.path.join(zip_dir, entry["file"])
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def main(zip_dir=ZIP_DIR):
    """Fetch the missing zips into `zip_dir`, then verify all of them; returns the exit code."""
    os.makedirs(zip_dir, exist_ok=True)
    entries = wanted_files()
    for e in entries:
        if not os.path.exists(os.path.join(zip_dir, e["file"])):
            try:
                fetch(e, zip_dir)
            except OSError as err:  # e.g. a file replaced by DWD (HTTP 404)
                print(f"FAILED {e['file']}: {err}")
    bad = verify(zip_dir, entries)
    for name in bad:
        print(f"MISMATCH {name}")
    if not bad:
        print(f"DOWNLOAD_OK {len(entries)} files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ZIP_DIR))
