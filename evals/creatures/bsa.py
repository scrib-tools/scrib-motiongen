# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal TES3 (Morrowind) BSA reader for local evaluation: list and extract files.
Usage: python bsa.py <archive.bsa> list [substring] | extract <out_dir> <path> [<path> ...]
Extracted Bethesda files stay on the user's machine (never committed, never shipped)."""
import struct, sys
from pathlib import Path


def read_index(path):
    data = Path(path).read_bytes()
    version, hash_off, count = struct.unpack_from("<III", data, 0)
    if version != 0x100:
        raise SystemExit(f"{path}: not a TES3 BSA (version {version:#x})")
    sizes = [struct.unpack_from("<II", data, 12 + 8 * i) for i in range(count)]
    name_offs = struct.unpack_from(f"<{count}I", data, 12 + 8 * count)
    names_base = 12 + 12 * count
    data_base = 12 + hash_off + 8 * count
    out = {}
    for i in range(count):
        s = names_base + name_offs[i]
        name = data[s:data.index(b"\0", s)].decode("latin-1").replace("\\", "/").lower()
        size, off = sizes[i]
        out[name] = (data_base + off, size)
    return data, out


def main(argv):
    data, idx = read_index(argv[0])
    if argv[1] == "list":
        sub = argv[2].lower() if len(argv) > 2 else ""
        for n in sorted(idx):
            if sub in n:
                print(n, idx[n][1])
    elif argv[1] == "extract":
        out = Path(argv[2])
        for p in argv[3:]:
            off, size = idx[p.lower().replace("\\", "/")]
            dst = out / p.lower()
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data[off:off + size])
            print("extracted", dst, size)


if __name__ == "__main__":
    main(sys.argv[1:])
