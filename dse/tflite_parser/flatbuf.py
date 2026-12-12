"""Minimal read-only FlatBuffers accessor (no external dependency).

Only the pieces a .tflite reader needs: tables, scalars, vectors, strings,
vectors of tables. Layout reference: https://flatbuffers.dev/internals/
"""

import struct


class Table:
    """A FlatBuffers table at byte offset `pos` of `buf`."""

    __slots__ = ("buf", "pos", "_vt", "_vt_len")

    def __init__(self, buf: memoryview, pos: int):
        self.buf = buf
        self.pos = pos
        soff = struct.unpack_from("<i", buf, pos)[0]
        self._vt = pos - soff
        self._vt_len = struct.unpack_from("<H", buf, self._vt)[0]

    # ---- field lookup -------------------------------------------------
    def _field(self, vt_off: int) -> int:
        """Absolute position of the field, or 0 when the field is absent."""
        if vt_off >= self._vt_len:
            return 0
        rel = struct.unpack_from("<H", self.buf, self._vt + vt_off)[0]
        return self.pos + rel if rel else 0

    def has(self, vt_off: int) -> bool:
        return self._field(vt_off) != 0

    # ---- scalars ------------------------------------------------------
    def scalar(self, vt_off: int, fmt: str, default=0):
        p = self._field(vt_off)
        return struct.unpack_from("<" + fmt, self.buf, p)[0] if p else default

    # ---- references ---------------------------------------------------
    def _deref(self, vt_off: int) -> int:
        p = self._field(vt_off)
        return p + struct.unpack_from("<I", self.buf, p)[0] if p else 0

    def table(self, vt_off: int):
        p = self._deref(vt_off)
        return Table(self.buf, p) if p else None

    def string(self, vt_off: int, default: str = "") -> str:
        p = self._deref(vt_off)
        if not p:
            return default
        n = struct.unpack_from("<I", self.buf, p)[0]
        return bytes(self.buf[p + 4 : p + 4 + n]).decode("utf-8", "replace")

    def vector_len(self, vt_off: int) -> int:
        p = self._deref(vt_off)
        return struct.unpack_from("<I", self.buf, p)[0] if p else 0

    def vector(self, vt_off: int, fmt: str) -> list:
        """Vector of scalars with struct format `fmt` (e.g. 'i', 'f', 'q')."""
        p = self._deref(vt_off)
        if not p:
            return []
        n = struct.unpack_from("<I", self.buf, p)[0]
        return list(struct.unpack_from(f"<{n}{fmt}", self.buf, p + 4))

    def tables(self, vt_off: int) -> list:
        """Vector of tables."""
        p = self._deref(vt_off)
        if not p:
            return []
        n = struct.unpack_from("<I", self.buf, p)[0]
        out = []
        for i in range(n):
            e = p + 4 + 4 * i
            out.append(Table(self.buf, e + struct.unpack_from("<I", self.buf, e)[0]))
        return out


def root(buf: memoryview) -> Table:
    return Table(buf, struct.unpack_from("<I", buf, 0)[0])
