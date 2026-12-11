"""Read an OpenEXR file into numpy without OpenCV: the offline Blender tools' linear renders and probes.

    from exr import read
    im = read(path)          # float32, H x W x C, channels in OpenCV's order (B, G, R[, A]), as cv2.imread(path, IMREAD_UNCHANGED)

OpenCV's EXR codec is switched on only by an environment variable (OPENCV_IO_ENABLE_OPENEXR), which this repository does not
use (tools/test_no_environment.py). Blender writes the renders as single-part scanline EXR, half or float, compressed with ZIP
(16 lines a block), ZIPS (one line) or not at all, and that is what this reads, bit for bit what OpenCV's decoder returns
(half to float32 is exact). Anything else -- tiled, multi-part, deep, PIZ / PXR24 / B44 / DWA, subsampled channels -- is
refused with the reason. The format: https://openexr.com/en/latest/OpenEXRFileLayout.html. Only the standard library and numpy.
"""
import struct
import zlib

import numpy as np

MAGIC = 20000630
_NONE, _RLE, _ZIPS, _ZIP = 0, 1, 2, 3
_LINES = {_NONE: 1, _ZIPS: 1, _ZIP: 16}
_TYPES = {0: np.dtype("<u4"), 1: np.dtype("<f2"), 2: np.dtype("<f4")}


class ExrError(ValueError):
    pass


def _cstr(buf, i):
    j = buf.index(b"\0", i)
    return buf[i:j].decode("latin-1"), j + 1


def _header(buf, path):
    magic, version = struct.unpack_from("<ii", buf, 0)
    if magic != MAGIC:
        raise ExrError(f"{path}: not an OpenEXR file")
    if version & 0x200 or version & 0x800 or version & 0x1000:
        raise ExrError(f"{path}: tiled, deep or multi-part EXR is not read here (version flags {version:#x})")
    i, attrs = 8, {}
    while buf[i] != 0:
        name, i = _cstr(buf, i)
        typ, i = _cstr(buf, i)
        (size,) = struct.unpack_from("<i", buf, i)
        i += 4
        attrs[name] = (typ, buf[i:i + size])
        i += size
    return attrs, i + 1


def _channels(raw, path):
    out, i = [], 0
    while raw[i] != 0:
        name, i = _cstr(raw, i)
        ptype, _plin, xs, ys = struct.unpack_from("<iB3xii", raw, i)
        i += 16
        if (xs, ys) != (1, 1):
            raise ExrError(f"{path}: channel {name} is subsampled ({xs} x {ys})")
        out.append((name, _TYPES[ptype]))
    return out                                  # sorted by name in the file, as the format requires


def _undo_zip(data, n):
    """zlib, then the predictor (byte deltas + 128), then the reorder (even bytes first, odd bytes second)"""
    t = np.frombuffer(zlib.decompress(data), np.uint8)
    if t.size != n:
        raise ExrError(f"a ZIP block decompressed to {t.size} bytes, not {n}")
    t = np.cumsum(t.astype(np.int64) - 128, dtype=np.int64) + 128   # t[i] = t[i-1] + d[i] - 128; the first byte is stored as is
    t = (t & 0xFF).astype(np.uint8)
    out = np.empty(n, np.uint8)
    h = (n + 1) // 2
    out[0::2], out[1::2] = t[:h], t[h:]
    return out


def read(path):
    """the EXR's pixels: float32 (half and float channels) or uint32, H x W x C, channels B, G, R, A, then the rest by name"""
    with open(path, "rb") as f:
        buf = f.read()
    attrs, i = _header(buf, path)
    comp = attrs["compression"][1][0]
    if comp not in _LINES:
        raise ExrError(f"{path}: compression {comp} is not read here (NONE, ZIPS and ZIP are)")
    chans = _channels(attrs["channels"][1], path)
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    lines = _LINES[comp]
    nblk = (h + lines - 1) // lines
    offsets = struct.unpack_from(f"<{nblk}Q", buf, i)
    line_bytes = sum(dt.itemsize for _, dt in chans) * w
    planes = {name: np.empty((h, w), np.float32 if dt.kind == "f" else dt.newbyteorder("=")) for name, dt in chans}
    for off in offsets:
        y, size = struct.unpack_from("<ii", buf, off)
        data = buf[off + 8:off + 8 + size]
        r0 = y - y0
        nl = min(lines, h - r0)
        n = line_bytes * nl
        block = np.frombuffer(data, np.uint8) if (comp == _NONE or size == n) else _undo_zip(data, n)
        if block.size != n:
            raise ExrError(f"{path}: block at line {y} holds {block.size} bytes, not {n}")
        k = 0
        for r in range(nl):                     # per line: each channel's w samples in turn
            for name, dt in chans:
                m = dt.itemsize * w
                planes[name][r0 + r] = np.frombuffer(block[k:k + m].tobytes(), dt)
                k += m
    order = [c for c in ("B", "G", "R", "A") if c in planes] + sorted(c for c in planes if c not in ("B", "G", "R", "A"))
    return np.stack([planes[c] for c in order], axis=2) if len(order) > 1 else planes[order[0]]
