"""Keep certified trial arrays losslessly on disk and map working copies into scratch space."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np


ARRAY_NAMES = ("xyz.npy", "normals.npy")
ARCHIVE_SUFFIX = ".delta.zst"


def transform(data, *, encode):
    """Apply or reverse row deltas and byte shuffling on the exact float32 bit patterns."""
    values = np.load(io.BytesIO(data), allow_pickle=False)
    if values.dtype != np.float32 or not values.flags.c_contiguous or values.ndim != 3:
        raise ValueError("Expected a C-contiguous native float32 chart array")
    header = data[:len(data) - values.nbytes]
    if encode:
        words = values.view(np.uint32)
        delta = words.copy()
        delta[:, 1:] -= words[:, :-1]
        payload = delta.view(np.uint8).reshape(-1, 4).T.tobytes()
    else:
        unshuffled = np.ascontiguousarray(values.view(np.uint8).reshape(4, -1).T)
        delta = unshuffled.view(np.uint32).reshape(values.shape)
        payload = np.cumsum(delta, axis=1, dtype=np.uint32).tobytes()
    return header + payload


def zstd(args, data):
    return subprocess.run(["zstd", "-q", "-c", *args], input=data, stdout=subprocess.PIPE,
                          check=True).stdout


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def relink(path, working, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Trial array checksum mismatch at {path}")
    working.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(working, data)
    with TemporaryDirectory(dir=path.parent) as folder:
        link = Path(folder) / path.name
        link.symlink_to(working)
        link.replace(path)


def relocate(band, scratch, *, pack):
    manifest = band / "compact_arrays.json"
    hashes = json.loads(manifest.read_text()) if manifest.exists() else {}
    if pack:
        for name in ARRAY_NAMES:
            for path in sorted(band.glob(f"tile_*/surfaces/sheet_0001/{name}")):
                relative = path.relative_to(band)
                if path.is_symlink():
                    continue
                original = path.read_bytes()
                archive = path.with_name(path.name + ARCHIVE_SUFFIX)
                write_atomic(archive, zstd(["-9"], transform(original, encode=True)))
                decoded = transform(zstd(["-d"], archive.read_bytes()), encode=False)
                if decoded != original:
                    raise ValueError(f"Trial archive round trip failed at {path}")
                hashes[str(relative)] = hashlib.sha256(original).hexdigest()
                write_atomic(manifest, (json.dumps(hashes, indent=2) + "\n").encode())
                relink(path, scratch / band.name / relative, decoded, hashes[str(relative)])
    else:
        for relative, expected in hashes.items():
            path = band / relative
            if path.is_file():
                continue
            archive = path.with_name(path.name + ARCHIVE_SUFFIX)
            decoded = transform(zstd(["-d"], archive.read_bytes()), encode=False)
            relink(path, scratch / band.name / relative, decoded, expected)
    return len(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "restore"))
    parser.add_argument("band", type=Path, nargs="+")
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    for band in args.band:
        count = relocate(band.resolve(), args.scratch.resolve(), pack=args.action == "pack")
        print(f"{band}: {count} archived arrays", flush=True)


if __name__ == "__main__":
    main()
