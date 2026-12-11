#!/usr/bin/env python3
"""Fetch the demo's textures (~3.2 GB) from the Hugging Face dataset marx161-cmd/audio-reactive-shaders-data
into <root>/textures/..., where <root> is your audio-reactive-shaders checkout. Resumable, SHA-256 checked.

    python3 fetch_demo_data.py /path/to/audio-reactive-shaders
"""
import hashlib, os, sys, urllib.request

BASE = "https://huggingface.co/datasets/marx161-cmd/audio-reactive-shaders-data/resolve/main/"
FILES = [  # size, sha256, path
    (16512, "48f87eeb346fbd5f280a6d0a48f7b7f7e1639fb58503fde2085c02a93b4e688f", "textures/kerr_v7/kn_disk_table_isco_20.npy"),
    (8595, "1f6689877e4d954a76590a1cab48f650a5436ece006539a9c4fc0ed844fb0daa", "textures/starfield/gaia_cube_g117_max/gaia_cube.json"),
    (2147483808, "1597f135630c724fa5693bc2bb3a37972740d5bed25de056267a51a551d2b8bd", "textures/starfield/gaia_cube_g117_max/sky64k_bc6h.bin"),
    (1073741952, "a2a3754eca8516916506b626152c067d453770c9705225b04f9e41bc6be32f3f", "textures/starfield/nebula_photo4.npy"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    for size, digest, rel in FILES:
        dst = os.path.join(root, rel)
        if os.path.exists(dst) and os.path.getsize(dst) == size and sha256(dst) == digest:
            print("ok     ", rel)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        part = dst + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(BASE + rel, headers={"Range": f"bytes={have}-"} if have else {})
        print("fetch  ", rel, f"({size / 1e6:.1f} MB)")
        with urllib.request.urlopen(req) as r, open(part, "ab" if have else "wb") as out:
            while chunk := r.read(1 << 22):
                out.write(chunk)
        if sha256(part) != digest:
            sys.exit(f"checksum mismatch: {rel} (delete {part} and retry)")
        os.replace(part, dst)
    print("done")


if __name__ == "__main__":
    main()
