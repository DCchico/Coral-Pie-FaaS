"""Optional same-process timings for the existing image-decoding block.

DECODE_DIAG=1 is read at import. When it is absent, every helper returns
without reading clocks or writing a file. Records are appended only after the
caller has stopped the original timers.
"""
import json
import os
import socket
import time

ENABLED = os.environ.get("DECODE_DIAG") == "1"


def clocks():
    return (time.perf_counter(), time.process_time(), time.thread_time())


def span(start):
    end = clocks()
    return {
        "wall_s": end[0] - start[0],
        "process_cpu_s": end[1] - start[1],
        "thread_cpu_s": end[2] - start[2],
    }


def empty_bracket():
    start = clocks()
    return span(start)


def process_identity():
    pid = os.getpid()
    start_ticks = None
    try:
        with open("/proc/self/stat", "r", encoding="ascii") as handle:
            text = handle.read()
        fields = text[text.rfind(")") + 2:].split()
        # Field 22 is starttime. Field 3 is the first token after comm.
        start_ticks = int(fields[19])
    except (OSError, IndexError, ValueError):
        start_ticks = None
    return {"pid": pid, "start_ticks": start_ticks, "hostname": socket.gethostname()}


class Capture:
    def __init__(self):
        self.steps = {}
        self.prefix = None
        self.suffix = None
        self.inner_wall_s = None
        self.empty_bracket = empty_bracket()
        self.identity = process_identity()
        self._prefix_start = clocks()

    def mark_inner_start(self):
        self.prefix = span(self._prefix_start)

    def add(self, name, start):
        self.steps[name] = span(start)

    def note_inner_wall(self, seconds):
        self.inner_wall_s = seconds

    def finish_suffix(self, start):
        self.suffix = span(start)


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


def record(capture, camera_id, frame_id, encoded, decoded, image):
    """Append one diagnostic line. The caller invokes this after original timers stop."""
    if capture is None:
        return None
    payload = {
        "camera_id": camera_id,
        "frame_id": frame_id,
        "pid": capture.identity["pid"],
        "start_ticks": capture.identity["start_ticks"],
        "hostname": capture.identity["hostname"],
        "encoded_bytes": _length(encoded),
        "decoded_bytes": _length(decoded),
        "shape": _shape(image),
        "inner_wall_s": capture.inner_wall_s,
        "prefix": capture.prefix,
        "suffix": capture.suffix,
        "steps": capture.steps,
        "empty_bracket": capture.empty_bracket,
    }
    path = os.environ.get("DECODE_DIAG_PATH")
    if not path:
        path = "/dev/shm/decode-diag-%s.jsonl" % capture.identity["hostname"]
    line = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
    return payload
