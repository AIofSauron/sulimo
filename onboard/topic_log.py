#!/usr/bin/env python3
"""PX4-inspired, non-blocking topic logger for the companion computer.

``AsyncTopicLogger`` deliberately separates producers from persistent storage:
flight/control/camera threads call :meth:`publish`, which only appends an immutable
record to a bounded queue.  One low-priority writer thread serializes that queue to a
self-describing binary ``.aigplog`` file.  When the queue is full a producer never
waits; the record is dropped, its per-topic sequence number leaves a visible gap, and
the final stats record reports the loss.

The format is intentionally small and dependency-free.  It is not PX4 ULog, but uses
the parts of PX4's logging model that matter here: named topics, a monotonic timestamp
on every sample, schemas in the log, asynchronous buffered writes, and explicit loss
accounting.  ``iter_records()`` is the stable reader used by the export and Blackbox
pairing tools.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Iterator


MAGIC = b"AIGPLOG\0"
VERSION = 1
FILE_HEADER = struct.Struct("<8sB7xQ")
RECORD_HEADER = struct.Struct("<cI")
SCHEMA_TAG = b"S"
DATA_TAG = b"D"
STATS_TAG = b"T"

_TYPE_NONE = 0
_TYPE_BOOL = 1
_TYPE_INT64 = 2
_TYPE_FLOAT64 = 3
_TYPE_TEXT = 4
_TYPE_NAMES = {
    _TYPE_NONE: "none", _TYPE_BOOL: "bool", _TYPE_INT64: "int64",
    _TYPE_FLOAT64: "float64", _TYPE_TEXT: "text",
}
_TYPE_CODES = {v: k for k, v in _TYPE_NAMES.items()}


@dataclass(frozen=True)
class TopicSpec:
    """A fixed record layout for one topic."""

    topic_id: int
    name: str
    fields: tuple[str, ...]
    kinds: tuple[int, ...]


@dataclass(frozen=True)
class _Sample:
    spec: TopicSpec
    timestamp_ns: int
    sequence: int
    values: tuple[Any, ...]


_STOP = object()


def _kind(value: Any) -> int:
    # bool is an int subclass, so it must be tested first.
    if isinstance(value, bool):
        return _TYPE_BOOL
    if isinstance(value, int):
        return _TYPE_INT64
    if isinstance(value, float):
        return _TYPE_FLOAT64
    # A first value of None is treated as text.  Producers in this project use an
    # empty string for optional textual fields, but this makes the logger tolerant.
    if value is None or isinstance(value, (str, bytes)):
        return _TYPE_TEXT
    raise TypeError(f"unsupported topic value type: {type(value).__name__}")


def _text(value: Any) -> bytes:
    if value is None:
        return b""
    return value if isinstance(value, bytes) else str(value).encode("utf-8", "replace")


def _pack_text16(value: str) -> bytes:
    data = value.encode("utf-8")
    if len(data) > 0xFFFF:
        raise ValueError("topic or field name exceeds 65535 bytes")
    return struct.pack("<H", len(data)) + data


def _unpack_text16(data: memoryview, offset: int) -> tuple[str, int]:
    if offset + 2 > len(data):
        raise ValueError("truncated text length")
    size = struct.unpack_from("<H", data, offset)[0]
    offset += 2
    if offset + size > len(data):
        raise ValueError("truncated text")
    return bytes(data[offset:offset + size]).decode("utf-8", "replace"), offset + size


def _encode_value(kind: int, value: Any) -> bytes:
    if kind == _TYPE_NONE:
        return b""
    if kind == _TYPE_BOOL:
        return struct.pack("<B", int(bool(value)))
    if kind == _TYPE_INT64:
        try:
            return struct.pack("<q", 0 if value in (None, "") else int(value))
        except (TypeError, ValueError):
            return struct.pack("<q", 0)
    if kind == _TYPE_FLOAT64:
        try:
            return struct.pack("<d", float("nan") if value in (None, "") else float(value))
        except (TypeError, ValueError):
            return struct.pack("<d", float("nan"))
    if kind == _TYPE_TEXT:
        text = _text(value)
        if len(text) > 0xFFFFFFFF:
            raise ValueError("topic text value exceeds 4 GiB")
        return struct.pack("<I", len(text)) + text
    raise ValueError(f"unknown field type {kind}")


def _decode_value(kind: int, data: memoryview, offset: int) -> tuple[Any, int]:
    if kind == _TYPE_NONE:
        return None, offset
    if kind == _TYPE_BOOL:
        if offset + 1 > len(data):
            raise ValueError("truncated bool")
        return bool(data[offset]), offset + 1
    if kind == _TYPE_INT64:
        if offset + 8 > len(data):
            raise ValueError("truncated int64")
        return struct.unpack_from("<q", data, offset)[0], offset + 8
    if kind == _TYPE_FLOAT64:
        if offset + 8 > len(data):
            raise ValueError("truncated float64")
        return struct.unpack_from("<d", data, offset)[0], offset + 8
    if kind == _TYPE_TEXT:
        if offset + 4 > len(data):
            raise ValueError("truncated text length")
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        if offset + size > len(data):
            raise ValueError("truncated text")
        return bytes(data[offset:offset + size]).decode("utf-8", "replace"), offset + size
    raise ValueError(f"unknown field type {kind}")


class AsyncTopicLogger:
    """A bounded, one-writer logger with an explicit no-block producer policy."""

    def __init__(self, path: str, *, queue_records: int = 16384,
                 flush_every_s: float = 1.0, fsync_every_s: float = 5.0):
        if queue_records < 1:
            raise ValueError("queue_records must be positive")
        self.path = path
        self.queue_records = int(queue_records)
        self.flush_every_s = max(0.0, float(flush_every_s))
        self.fsync_every_s = max(0.0, float(fsync_every_s))
        self._queue: queue.Queue[_Sample | object] = queue.Queue(maxsize=self.queue_records)
        self._lock = threading.RLock()
        self._topics: dict[str, TopicSpec] = {}
        self._sequence: dict[str, int] = {}
        self._dropped: dict[str, int] = {}
        self._accepted = 0
        self._written = 0
        self._write_errors = 0
        self._max_depth = 0
        self._error: str | None = None
        self._accepting = True
        self._closed = False
        self._created_ns = time.monotonic_ns()
        self._finished_ns: int | None = None
        self._thread = threading.Thread(target=self._writer, name="aigp-topic-log", daemon=True)
        self._thread.start()

    def publish(self, topic: str, fields: Iterable[str], values: Iterable[Any], *,
                timestamp_ns: int | None = None) -> bool:
        """Queue one state/event record, returning ``False`` if it was dropped.

        This method never blocks on disk I/O or a full queue.  Fields become immutable
        after a topic's first accepted publication, matching PX4 topic schemas.
        """
        names = tuple(str(field) for field in fields)
        vals = tuple(values)
        if not topic or not names or len(names) != len(vals):
            raise ValueError("topic needs a name and equally sized, non-empty fields/values")
        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        with self._lock:
            if not self._accepting:
                return False
            spec = self._topics.get(topic)
            if spec is None:
                spec = TopicSpec(len(self._topics) + 1, str(topic), names,
                                 tuple(_kind(value) for value in vals))
                self._topics[topic] = spec
                self._sequence[topic] = 0
            elif spec.fields != names:
                raise ValueError(f"topic {topic!r} changed fields; schemas are immutable")
            sequence = self._sequence[topic] + 1
            self._sequence[topic] = sequence
            try:
                self._queue.put_nowait(_Sample(spec, ts, sequence, vals))
            except queue.Full:
                self._dropped[topic] = self._dropped.get(topic, 0) + 1
                return False
            self._accepted += 1
            # qsize() is advisory, but is adequate as a high-water diagnostic.
            self._max_depth = max(self._max_depth, self._queue.qsize())
            return True

    def close(self) -> dict[str, Any]:
        """Drain the queue, atomically finish the log, and return loss statistics."""
        with self._lock:
            if self._closed:
                return self.stats()
            self._accepting = False
            self._finished_ns = time.monotonic_ns()
        # Blocking is acceptable only at shutdown: it guarantees all accepted samples
        # precede the trailer rather than truncating an otherwise useful flight log.
        # If opening/writing the log already killed the writer, drain rather than
        # waiting forever on a full queue.
        while self._thread.is_alive():
            try:
                self._queue.put(_STOP, timeout=0.1)
                break
            except queue.Full:
                pass
        if not self._thread.is_alive():
            while True:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
        self._thread.join(timeout=30.0)
        with self._lock:
            self._closed = True
            if self._thread.is_alive() and self._error is None:
                self._error = "writer did not stop within 30 seconds"
            return self.stats()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format": "aigplog", "version": VERSION, "path": self.path,
                "created_monotonic_ns": self._created_ns,
                "finished_monotonic_ns": self._finished_ns,
                "queue_capacity_records": self.queue_records,
                "queue_high_water_records": self._max_depth,
                "accepted_records": self._accepted, "written_records": self._written,
                "dropped_records": dict(sorted(self._dropped.items())),
                "write_errors": self._write_errors, "writer_error": self._error,
                "topics": {name: {"id": spec.topic_id, "fields": list(spec.fields),
                                    "types": [_TYPE_NAMES[k] for k in spec.kinds]}
                           for name, spec in sorted(self._topics.items())},
            }

    def _write_record(self, fh, tag: bytes, payload: bytes) -> None:
        fh.write(RECORD_HEADER.pack(tag, len(payload)))
        fh.write(payload)

    def _encode_schema(self, spec: TopicSpec) -> bytes:
        body = bytearray(struct.pack("<H", spec.topic_id))
        body.extend(_pack_text16(spec.name))
        body.extend(struct.pack("<H", len(spec.fields)))
        for field, kind in zip(spec.fields, spec.kinds):
            body.extend(_pack_text16(field))
            body.extend(struct.pack("<B", kind))
        return bytes(body)

    def _encode_sample(self, sample: _Sample) -> bytes:
        body = bytearray(struct.pack("<HQQ", sample.spec.topic_id, sample.timestamp_ns, sample.sequence))
        for kind, value in zip(sample.spec.kinds, sample.values):
            body.extend(_encode_value(kind, value))
        return bytes(body)

    def _writer(self) -> None:
        registered: set[int] = set()
        last_flush = last_sync = time.monotonic()
        try:
            with open(self.path, "wb", buffering=1024 * 1024) as fh:
                fh.write(FILE_HEADER.pack(MAGIC, VERSION, self._created_ns))
                while True:
                    item: _Sample | object | None
                    try:
                        item = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        item = None
                    if item is _STOP:
                        self._queue.task_done()
                        break
                    if isinstance(item, _Sample):
                        try:
                            if item.spec.topic_id not in registered:
                                self._write_record(fh, SCHEMA_TAG, self._encode_schema(item.spec))
                                registered.add(item.spec.topic_id)
                            self._write_record(fh, DATA_TAG, self._encode_sample(item))
                            with self._lock:
                                self._written += 1
                        except Exception as exc:  # Do not let one bad record kill flight logging.
                            with self._lock:
                                self._write_errors += 1
                                self._error = f"{type(exc).__name__}: {exc}"
                        finally:
                            self._queue.task_done()
                    current = time.monotonic()
                    if self.flush_every_s == 0.0 or current - last_flush >= self.flush_every_s:
                        fh.flush()
                        last_flush = current
                    if self.fsync_every_s == 0.0 or current - last_sync >= self.fsync_every_s:
                        fh.flush()
                        os.fsync(fh.fileno())
                        last_sync = current
                trailer = json.dumps(self.stats(), sort_keys=True, separators=(",", ":")).encode("utf-8")
                self._write_record(fh, STATS_TAG, trailer)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception as exc:
            with self._lock:
                self._write_errors += 1
                self._error = f"{type(exc).__name__}: {exc}"


def iter_records(path: str, on_truncated: str = "raise") -> Iterator[dict[str, Any]]:
    """Yield schemas, data and final stats from an ``.aigplog`` file.

    A truncated file (power pulled mid-run: no trailer, possibly a cut last record)
    raises ``ValueError`` by default instead of silently inventing samples. With
    ``on_truncated="stop"`` every record before the damage is yielded, then one
    ``{"type": "truncated", "records": N, "error": ...}`` record, and iteration ends. A
    file that simply ends cleanly without a stats trailer yields no such record; callers
    that care check whether a ``stats`` record was seen.
    """
    if on_truncated not in ("raise", "stop"):
        raise ValueError("on_truncated must be 'raise' or 'stop'")
    count = 0
    try:
        for record in _iter_records(path):
            count += 1
            yield record
    except ValueError as exc:
        if on_truncated == "raise" or count == 0:
            raise
        yield {"type": "truncated", "records": count, "error": str(exc)}


def _iter_records(path: str) -> Iterator[dict[str, Any]]:
    schemas: dict[int, TopicSpec] = {}
    with open(path, "rb") as fh:
        header = fh.read(FILE_HEADER.size)
        if len(header) != FILE_HEADER.size:
            raise ValueError("not an AIGP topic log (truncated header)")
        magic, version, created_ns = FILE_HEADER.unpack(header)
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"unsupported AIGP topic log: magic={magic!r}, version={version}")
        yield {"type": "header", "version": version, "created_monotonic_ns": created_ns}
        while True:
            h = fh.read(RECORD_HEADER.size)
            if not h:
                return
            if len(h) != RECORD_HEADER.size:
                raise ValueError("truncated record header")
            tag, size = RECORD_HEADER.unpack(h)
            payload = fh.read(size)
            if len(payload) != size:
                raise ValueError("truncated record payload")
            view = memoryview(payload)
            if tag == SCHEMA_TAG:
                if len(view) < 2:
                    raise ValueError("truncated schema")
                topic_id = struct.unpack_from("<H", view, 0)[0]
                name, offset = _unpack_text16(view, 2)
                if offset + 2 > len(view):
                    raise ValueError("truncated schema field count")
                nfields = struct.unpack_from("<H", view, offset)[0]
                offset += 2
                fields, kinds = [], []
                for _ in range(nfields):
                    field, offset = _unpack_text16(view, offset)
                    if offset + 1 > len(view):
                        raise ValueError("truncated schema type")
                    kind = view[offset]
                    offset += 1
                    if kind not in _TYPE_NAMES:
                        raise ValueError(f"unknown schema type {kind}")
                    fields.append(field)
                    kinds.append(kind)
                if offset != len(view):
                    raise ValueError("extra bytes in schema")
                spec = TopicSpec(topic_id, name, tuple(fields), tuple(kinds))
                schemas[topic_id] = spec
                yield {"type": "schema", "topic": name, "topic_id": topic_id,
                       "fields": list(fields), "field_types": [_TYPE_NAMES[k] for k in kinds]}
            elif tag == DATA_TAG:
                if len(view) < struct.calcsize("<HQQ"):
                    raise ValueError("truncated data record")
                topic_id, timestamp_ns, sequence = struct.unpack_from("<HQQ", view, 0)
                spec = schemas.get(topic_id)
                if spec is None:
                    raise ValueError(f"data record refers to unknown topic id {topic_id}")
                offset = struct.calcsize("<HQQ")
                values = []
                for kind in spec.kinds:
                    value, offset = _decode_value(kind, view, offset)
                    values.append(value)
                if offset != len(view):
                    raise ValueError("extra bytes in data record")
                yield {"type": "data", "topic": spec.name, "topic_id": topic_id,
                       "timestamp_ns": timestamp_ns, "sequence": sequence,
                       "fields": list(spec.fields), "values": values}
            elif tag == STATS_TAG:
                yield {"type": "stats", "stats": json.loads(payload.decode("utf-8"))}
            else:
                raise ValueError(f"unknown record tag {tag!r}")
