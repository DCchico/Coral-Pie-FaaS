"""Optional same-process timings for the existing image-decoding block.

DECODE_DIAG=1 is read at import. When it is absent, no clocks, identity files,
or diagnostic files are touched. Records are buffered in memory at the
pre-state boundary and written only by flush(), which the handler calls from
its existing finally block after the response has been built. flush() does
not raise.
"""
import json
import os
import time

ENABLED = os.environ.get("DECODE_DIAG") == "1"
MAX_RECORDS = 1600
MAX_BYTES = 4 * 1024 * 1024

_IDENTITY = None
_BRACKET = None
_PENDING = []
_PENDING_BYTES = 0
_DROPPED = 0
_WRITE_ERROR = None
_FLUSHES = []


def clocks():
    return (time.perf_counter(), time.process_time(), time.thread_time())


def _between(start, end):
    return {
        "wall_s": end[0] - start[0],
        "process_cpu_s": end[1] - start[1],
        "thread_cpu_s": end[2] - start[2],
    }


def _process_identity():
    pid = os.getpid()
    start_ticks = None
    try:
        with open("/proc/self/stat", "r", encoding="ascii") as handle:
            text = handle.read()
        fields = text[text.rfind(")") + 2:].split()
        start_ticks = int(fields[19])
    except (OSError, IndexError, ValueError):
        start_ticks = None
    hostname = None
    try:
        hostname = os.uname().nodename
    except OSError:
        hostname = None
    return {"pid": pid, "start_ticks": start_ticks, "hostname": hostname}


def _ensure_cached():
    global _IDENTITY, _BRACKET
    if _IDENTITY is None:
        _IDENTITY = _process_identity()
        _BRACKET = _between(clocks(), clocks())
    return _IDENTITY, _BRACKET


if ENABLED:
    _ensure_cached()


class Capture:
    def __init__(self):
        identity, bracket = _ensure_cached()
        self.identity = identity
        self.empty_bracket = bracket
        self.steps = {}
        self.prefix = None
        self.suffix = None
        self.inner = None
        self.outer = None
        self.inner_wall_s = None
        self._outer_start = clocks()
        self._inner_start = None
        self._suffix_start = None

    def mark_inner_start(self):
        self._inner_start = clocks()
        self.prefix = _between(self._outer_start, self._inner_start)

    def add(self, name, start):
        self.steps[name] = _between(start, clocks())

    def note_inner_wall(self, seconds):
        end = clocks()
        self.inner_wall_s = seconds
        if self._inner_start is not None:
            self.inner = _between(self._inner_start, end)
        self._suffix_start = end

    def finish_suffix(self):
        end = clocks()
        if self._suffix_start is not None:
            self.suffix = _between(self._suffix_start, end)
        self.outer = _between(self._outer_start, end)


def start_prefix():
    if not ENABLED:
        return None
    return Capture()


def _length(value):
    if value is None:
        return None
    try:
        return len(value)
    except TypeError:
        return None


def _shape(image):
    if image is None or not hasattr(image, "shape"):
        return None
    try:
        return [int(item) for item in image.shape]
    except (TypeError, ValueError):
        return None


def enqueue(capture, camera_id, frame_id, encoded, decoded, image):
    """Remember one record. This is memory work only; it does not open a file."""
    if capture is None or not ENABLED:
        return None
    global _PENDING_BYTES, _DROPPED
    payload = {
        "kind": "frame",
        "run_id": os.environ.get("RUN_ID"),
        "camera_id": camera_id,
        "frame_id": frame_id,
        "pid": capture.identity["pid"],
        "start_ticks": capture.identity["start_ticks"],
        "hostname": capture.identity["hostname"],
        "encoded_bytes": _length(encoded),
        "decoded_bytes": _length(decoded),
        "shape": _shape(image),
        "inner_wall_s": capture.inner_wall_s,
        "inner": capture.inner,
        "outer": capture.outer,
        "prefix": capture.prefix,
        "suffix": capture.suffix,
        "steps": capture.steps,
        "empty_bracket": capture.empty_bracket,
        "gap_buffer_wall_s": None,
    }
    started = time.perf_counter()
    payload["gap_buffer_wall_s"] = 0.0
    line = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    payload["gap_buffer_wall_s"] = time.perf_counter() - started
    line = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    if len(_PENDING) >= MAX_RECORDS or _PENDING_BYTES + len(line) > MAX_BYTES:
        _DROPPED += 1
        return None
    _PENDING.append(line)
    _PENDING_BYTES += len(line)
    return payload


def status():
    return {
        "enabled": ENABLED,
        "pending": len(_PENDING),
        "pending_bytes": _PENDING_BYTES,
        "dropped": _DROPPED,
        "write_error": _WRITE_ERROR,
        "flushes": list(_FLUSHES),
    }


def flush():
    """Write buffered lines. Storage errors stay in status() and do not propagate."""
    global _PENDING, _PENDING_BYTES, _WRITE_ERROR
    if not ENABLED:
        return None
    if not _PENDING and _DROPPED == 0 and _WRITE_ERROR is None:
        return None
    identity, _bracket = _ensure_cached()
    hostname = identity.get("hostname") or "unknown"
    path = os.environ.get("DECODE_DIAG_PATH")
    if not path:
        path = "/dev/shm/decode-diag-%s.jsonl" % hostname
    batch = b"".join(_PENDING)
    started = time.perf_counter()
    try:
        with open(path, "ab") as handle:
            handle.write(batch)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        _WRITE_ERROR = "%s: %s" % (type(exc).__name__, exc)
        return None
    elapsed = time.perf_counter() - started
    count = len(_PENDING)
    _PENDING = []
    _PENDING_BYTES = 0
    trailer = {
        "kind": "flush",
        "run_id": os.environ.get("RUN_ID"),
        "hostname": hostname,
        "pid": identity.get("pid"),
        "start_ticks": identity.get("start_ticks"),
        "records": count,
        "bytes": len(batch),
        "flush_wall_s": elapsed,
        "dropped_over_bound": _DROPPED,
        "write_error": _WRITE_ERROR,
    }
    trailer_line = json.dumps(trailer, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    trailer_started = time.perf_counter()
    try:
        with open(path, "ab") as handle:
            handle.write(trailer_line)
            handle.flush()
    except OSError as exc:
        _WRITE_ERROR = "%s: %s" % (type(exc).__name__, exc)
    _FLUSHES.append({"records": count, "bytes": len(batch), "flush_wall_s": elapsed, "path": path})
    return trailer
