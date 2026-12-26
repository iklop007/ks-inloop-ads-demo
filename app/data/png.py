"""纯标准库 PNG 编码器（8-bit RGB，无调色板）。

不依赖 PIL：png chunk 结构 + zlib 压缩 + CRC32。
"""
import struct
import zlib


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def encode_png(rgb: bytes, width: int, height: int) -> bytes:
    """rgb: 宽×高×3 的连续字节。"""
    row_size = width * 3
    raw = b"".join(b"\x00" + rgb[i:i + row_size] for i in range(0, len(rgb), row_size))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8bit, color type 2 (truecolor)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw, 6))
            + _chunk(b"IEND", b""))


def numpy_to_png(img) -> bytes:
    """img: (H, W, 3) uint8 numpy 数组 → PNG bytes。"""
    h, w, _ = img.shape
    return encode_png(img.tobytes(), w, h)
