"""Repack ternary.bin from version 1 (int8 per weight) to version 2 (2 bits per weight, I2_S-style).
Usage: python3 tests/ternary/pack.py <in.bin> <out.bin>"""
import struct
import sys

import numpy as np


def main():
    data = open(sys.argv[1], "rb").read()
    assert data[:4] == b"TERN"
    version, count = struct.unpack_from("<II", data, 4)
    assert version == 1
    out, at = bytearray(b"TERN" + struct.pack("<II", 2, count)), 12
    for _ in range(count):
        kind, o, i, kh, kw, pad = struct.unpack_from("<6I", data, at)
        at += 24
        n = o * i * kh * kw
        out += data[at - 24:at] + data[at:at + 8 * o]
        at += 8 * o
        w = np.frombuffer(data, dtype=np.int8, count=n, offset=at)
        at += n
        codes = np.where(w == 1, 1, np.where(w == -1, 2, 0)).astype(np.uint8)
        codes = np.concatenate([codes, np.zeros((-n) % 4, np.uint8)]).reshape(-1, 4)
        out += (codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6).astype(np.uint8).tobytes()
    assert at == len(data)
    open(sys.argv[2], "wb").write(bytes(out))
    print(f"{len(data)} → {len(out)} bytes")


if __name__ == "__main__":
    main()
