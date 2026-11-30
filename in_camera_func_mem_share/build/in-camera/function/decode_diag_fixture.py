#!/usr/bin/env python3
"""Capture fixture. The handler execution half runs inside the built image."""
import importlib
import json
import os
import tempfile
from pathlib import Path

HANDLER = Path(__file__).with_name("handler.py").read_text()
SAVED_TIMING_KEYS = ("retrieval", "storage", "image_decoding")


def assert_original_order():
    b64 = HANDLER.index("decoded_image = base64.b64decode(encoded_image)")
    view = HANDLER.index("nparr = np.frombuffer(decoded_image, np.uint8)")
    imdecode = HANDLER.index("image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)")
    logged = HANDLER.index('logging.info(f"Successfully decoded image, shape: {image.shape}")')
    stopped = HANDLER.index('metrics["timings"]["image_decoding"] = time.time() - decode_start')
    queued = HANDLER.index("decode_diag.enqueue(")
    state = HANDLER.index("state_handling_start = time.time()")
    flushed = HANDLER.index("decode_diag.flush()")
    if not (b64 < view < imdecode < logged < stopped < queued < state < flushed):
        raise SystemExit("original decode order or flush placement changed")


def loader_saved_keys(timings):
    return {key: timings[key] for key in SAVED_TIMING_KEYS if key in timings}


class Shape:
    shape = (4, 6, 3)


def main():
    assert_original_order()
    dropped = loader_saved_keys({"image_decoding": 0.027, "retrieval": 0.001, "storage": 0.002, "diag_base64_wall_s": 0.004})
    if "diag_base64_wall_s" in dropped:
        raise SystemExit("frozen loader would have kept a diagnostic timing key")

    os.environ.pop("DECODE_DIAG", None)
    os.environ.pop("DECODE_DIAG_PATH", None)
    import decode_diag as module
    module = importlib.reload(module)
    if module.ENABLED or module.start_prefix() is not None:
        raise SystemExit("flag-off path armed a capture")
    module.flush()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "diag.jsonl"
        os.environ["DECODE_DIAG"] = "1"
        os.environ["DECODE_DIAG_PATH"] = str(path)
        os.environ["RUN_ID"] = "run-fixture"
        on = importlib.reload(module)
        capture = on.start_prefix()
        capture.mark_inner_start()
        capture.add("base64", on.clocks())
        capture.add("numpy_view", on.clocks())
        capture.add("imdecode", on.clocks())
        capture.add("success_log", on.clocks())
        capture.note_inner_wall(0.0)
        capture.finish_suffix()
        on.enqueue(capture, "vDAG6", 300, "", b"", Shape())
        if path.exists():
            raise SystemExit("enqueue wrote a file inside the pre-state gap")
        on.flush()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        frame = [row for row in rows if row["kind"] == "frame"][0]
        trailer = [row for row in rows if row["kind"] == "flush"][0]
        if frame["inner_wall_s"] != 0.0 or frame["encoded_bytes"] != 0:
            raise SystemExit("explicit zero missing: %s" % frame)
        if "not_run" in frame["steps"] or frame["inner"] is None or frame["outer"] is None:
            raise SystemExit("aligned brackets missing")
        if frame["run_id"] != "run-fixture" or frame["pid"] != os.getpid() or not frame["start_ticks"]:
            raise SystemExit("identity missing: %s" % frame)
        if frame["shape"] != [4, 6, 3] or trailer["flush_wall_s"] < 0 or trailer["records"] != 1:
            raise SystemExit("flush trailer incomplete: %s" % trailer)
        # A second copy of the same frame is preserved, not overwritten.
        on.enqueue(capture, "vDAG6", 300, "abcd", b"\xff", Shape())
        on.flush()
        again = [json.loads(line) for line in path.read_text().splitlines() if json.loads(line)["kind"] == "frame"]
        if len(again) != 2:
            raise SystemExit("duplicate record was overwritten")
        blocked = Path(tmp) / "blocked"
        blocked.mkdir()
        os.environ["DECODE_DIAG_PATH"] = str(blocked)
        on.enqueue(capture, "vDAG12", 301, "abcd", b"\xff", Shape())
        if on.flush() is None and on.status()["write_error"] is None and on.status()["pending"] == 0:
            raise SystemExit("storage failure was hidden")
        if on.status()["pending"] != 1:
            raise SystemExit("failed record was discarded: %s" % on.status())
    print("FIXTURE_OK")


if __name__ == "__main__":
    main()
