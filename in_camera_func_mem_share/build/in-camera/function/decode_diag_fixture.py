#!/usr/bin/env python3
"""Local capture fixture. It does not import the handler or start a workload."""
import importlib
import json
import os
import tempfile
from pathlib import Path

HANDLER = Path(__file__).with_name("handler.py").read_text()


def assert_original_order():
    b64 = HANDLER.index("decoded_image = base64.b64decode(encoded_image)")
    view = HANDLER.index("nparr = np.frombuffer(decoded_image, np.uint8)")
    imdecode = HANDLER.index("image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)")
    logged = HANDLER.index('logging.info(f"Successfully decoded image, shape: {image.shape}")')
    stopped = HANDLER.index('metrics["timings"]["image_decoding"] = time.time() - decode_start')
    recorded = HANDLER.index("decode_diag.record(")
    if not (b64 < view < imdecode < logged < stopped < recorded):
        raise SystemExit("original decode order changed")
    if "Successfully decoded image" not in HANDLER[imdecode:stopped]:
        raise SystemExit("success log left the original inner timer")


def loader_saved_keys(timings):
    """The frozen 8aff307b emitter persists only these timing names."""
    saved = {}
    for key in ("retrieval", "storage", "image_decoding"):
        if key in timings:
            saved[key] = timings[key]
    return saved


def join_records(paths, expected):
    rows = []
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    found = {}
    duplicates = []
    for row in rows:
        key = (row["camera_id"], row["frame_id"])
        if key in found:
            duplicates.append({"camera_id": key[0], "frame_id": key[1], "reason": "duplicate"})
        found[key] = row
    missing = []
    for item in expected:
        key = (item["camera_id"], item["frame_id"])
        if key not in found:
            missing.append({"camera_id": key[0], "frame_id": key[1], "reason": "missing_diag_record"})
    return {"rows": rows, "duplicates": duplicates, "missing": missing}


def main():
    assert_original_order()
    dropped = loader_saved_keys({
        "image_decoding": 0.027,
        "retrieval": 0.001,
        "storage": 0.002,
        "diag_base64_wall_s": 0.004,
    })
    if "diag_base64_wall_s" in dropped or dropped["image_decoding"] != 0.027:
        raise SystemExit("loader persistence model is wrong")

    os.environ.pop("DECODE_DIAG", None)
    os.environ.pop("DECODE_DIAG_PATH", None)
    import decode_diag as off
    importlib.reload(off)
    if off.ENABLED or off.start_prefix() is not None or off.record(None, "c", 1, "", b"", None) is not None:
        raise SystemExit("flag-off path wrote a diagnostic")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "one.jsonl"
        os.environ["DECODE_DIAG"] = "1"
        os.environ["DECODE_DIAG_PATH"] = str(path)
        on = importlib.reload(off)
        capture = on.start_prefix()
        capture.mark_inner_start()
        capture.add("base64", on.clocks())
        capture.add("numpy_view", on.clocks())
        capture.add("imdecode", on.clocks())
        capture.add("success_log", on.clocks())
        capture.note_inner_wall(0.0)
        suffix = on.clocks()
        capture.finish_suffix(suffix)
        on.record(capture, "vDAG6", 300, "", b"", type("I", (), {"shape": (0, 0, 0)})())
        # A second call with a positive explicit zero inner wall and a real buffer.
        capture = on.start_prefix()
        capture.mark_inner_start()
        capture.add("numpy_view", on.clocks())
        capture.note_inner_wall(0.031)
        capture.finish_suffix(on.clocks())
        on.record(capture, "vDAG6", 301, "abcd", b"\xff", type("I", (), {"shape": (2, 2, 3)})())
        on.record(capture, "vDAG6", 301, "abcd", b"\xff", type("I", (), {"shape": (2, 2, 3)})())
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        first = rows[0]
        if first["inner_wall_s"] != 0.0 or first["steps"]["numpy_view"]["wall_s"] < 0:
            raise SystemExit("explicit zero was dropped")
        if "not_run" in first["steps"]:
            raise SystemExit("absent step was stored as a value")
        if first["encoded_bytes"] != 0 or first["decoded_bytes"] != 0:
            raise SystemExit("empty buffers were not a known zero length")
        second = rows[1]
        if second["encoded_bytes"] != 4 or second["decoded_bytes"] != 1 or second["shape"] != [2, 2, 3]:
            raise SystemExit("size or shape correspondence failed: %s" % second)
        if second["pid"] != os.getpid() or second["start_ticks"] in (None, 0):
            raise SystemExit("process identity missing: %s" % second["start_ticks"])
        joined = join_records([path], [
            {"camera_id": "vDAG6", "frame_id": 300},
            {"camera_id": "vDAG6", "frame_id": 301},
            {"camera_id": "vDAG12", "frame_id": 300},
        ])
        if joined["missing"] != [{"camera_id": "vDAG12", "frame_id": 300, "reason": "missing_diag_record"}]:
            raise SystemExit("missing join failed: %s" % joined["missing"])
        if len(joined["duplicates"]) != 1 or joined["duplicates"][0]["frame_id"] != 301:
            raise SystemExit("duplicate join failed: %s" % joined["duplicates"])
    print("FIXTURE_OK")


if __name__ == "__main__":
    main()
