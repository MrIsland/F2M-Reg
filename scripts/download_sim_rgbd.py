"""Download verified Sim-RGBD archives for use with unpack_sim_rgbd.py."""
import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError

RELEASE = "https://github.com/MrIsland/F2M-Reg/releases/download/sim-rgbd-v1/"
METADATA = "Sim-RGBD-metadata.zip"
METADATA_SHA256 = "2b0bf81fb608fcd3dac8acebcee5c6f54de8f9f151b922b68abff1f67e5a5da1"
METADATA_BYTES = 6473519
FILES = ("README.md", "unpack_sim_rgbd.py", "train.txt", "test.txt",
         "cameras.zip", "manifest.csv", "SHA256SUMS")
ATTEMPTS = 4
CHUNK = 1024 * 1024


def sha256(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            sha.update(block)
    return sha.hexdigest()


def check_file(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Expected a regular file at " + str(path))


def transfer(asset, part, total, offset):
    headers = {"Range": "bytes={}-".format(offset)} if offset else {}
    request = urllib.request.Request(RELEASE + asset, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        ranges = [v for k, v in response.headers.items() if k.lower() == "content-range"]
        if response.status == 206:
            expected = "bytes {}-{}/{}".format(offset, total - 1, total)
            if not offset or ranges != [expected]:
                raise ValueError("Invalid Content-Range for " + asset)
        elif response.status == 200 and not ranges:
            offset = 0  # The server may ignore Range and send the whole file.
        else:
            raise ValueError("Unexpected HTTP status {}".format(response.status))
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != total - offset:
            raise ValueError("Unexpected Content-Length for " + asset)

        flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(part, flags, 0o600), "wb") as stream:
            if os.fstat(stream.fileno()).st_nlink != 1:
                raise ValueError("Refusing to modify a linked file")
            if offset:
                if stream.seek(0, os.SEEK_END) != offset:
                    raise ValueError("Partial download changed during transfer")
            else:
                stream.truncate(0)
            written = offset
            for block in iter(lambda: response.read(CHUNK), b""):
                written += len(block)
                if written > total:
                    raise ValueError("Oversized response for " + asset)
                stream.write(block)
            if written != total:
                raise HTTPException("Incomplete response for " + asset)


def download(asset, path, expected, total):
    check_file(path)
    if path.exists():
        if path.stat().st_size != total or sha256(path) != expected:
            raise ValueError("Conflicting file {}. Move it or choose another --output.".format(path))
        print("Verified", path, flush=True)
        return

    part = path.with_name(".{}.{}.part".format(path.name, expected[:16]))
    restart = False
    for attempt in range(ATTEMPTS):
        check_file(part)
        offset = part.stat().st_size if part.exists() else 0
        if offset > total or (part.exists() and part.stat().st_nlink != 1):
            raise ValueError("Unexpected partial file " + str(part))
        if restart or (offset == total and sha256(part) != expected):
            offset = 0
            restart = False
        try:
            if offset < total:
                print("Downloading {} from byte {}".format(asset, offset), flush=True)
                transfer(asset, part, total, offset)
                if part.stat().st_size != total or sha256(part) != expected:
                    raise ValueError("SHA-256 mismatch for " + asset)
            break
        except (OSError, HTTPException, ValueError) as exc:
            if isinstance(exc, HTTPError):
                if exc.code < 500 and exc.code not in (408, 416, 429):
                    raise
                restart = exc.code == 416
            if attempt == ATTEMPTS - 1:
                raise
            print("Retrying {} ({})".format(asset, exc), file=sys.stderr)
            time.sleep(2 ** attempt)
    # Link only a verified archive. A concurrent download cannot overwrite a user file.
    os.link(part, path)
    part.unlink()


def metadata(root):
    archive = root / METADATA
    download(METADATA, archive, METADATA_SHA256, METADATA_BYTES)
    with zipfile.ZipFile(archive) as package:
        contents = {name: package.read("Sim-RGBD/" + name) for name in FILES}
    for name, data in contents.items():
        path = root / name
        check_file(path)
        if path.exists() and (path.stat().st_size != len(data) or path.read_bytes() != data):
            raise ValueError("Conflicting file {}. Choose a separate --output directory.".format(path))
    for name, data in contents.items():
        if not (root / name).exists():
            with (root / name).open("xb") as stream:
                stream.write(data)
    with (root / "manifest.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--scenes", nargs="+", help="Scene IDs, e.g. 49 35 (default: the entire split)")
    parser.add_argument("--output", type=Path, required=True, help="Download directory for metadata and ZIPs")
    args = parser.parse_args()
    root = args.output.absolute()
    folder = root / args.split
    if any(p.is_symlink() for p in (folder, *folder.parents)):
        parser.error("Choose a download directory without symbolic links")
    root.mkdir(parents=True, exist_ok=True)
    rows = [row for row in metadata(root) if row["split"] == args.split]
    if args.scenes:
        missing = set(args.scenes) - {row["scene"] for row in rows}
        if missing:
            parser.error("Unknown {} scene IDs: {}".format(args.split, ", ".join(sorted(missing))))
        rows = [row for row in rows if row["scene"] in args.scenes]
    folder.mkdir(exist_ok=True)
    for i, row in enumerate(rows, 1):
        name = row["scene"] + ".zip"
        print("[{}/{}]".format(i, len(rows)), end=" ", flush=True)
        download(args.split + "-" + name, folder / name, row["sha256"], int(row["bytes"]))
    print("Verified {} {} archives in {}".format(len(rows), args.split, root))


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError, zipfile.BadZipFile) as exc:
        sys.exit("Download failed: {}. Rerun to resume incomplete archives.".format(exc))
