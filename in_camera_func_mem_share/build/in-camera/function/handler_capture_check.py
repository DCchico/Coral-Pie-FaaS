#!/usr/bin/env python3
"""Run inside the diagnostic image. Exercises handler.handle, not the helper alone."""
import base64
import json
import os
import sys

sys.path.insert(0, "/home/app/function")
os.environ.setdefault("DECODE_DIAG", "1")
os.environ.setdefault("DECODE_DIAG_PATH", "/tmp/handler-capture.jsonl")
os.environ.setdefault("RUN_ID", "handler-capture-check")

import cv2
import numpy as np

image = np.zeros((8, 8, 3), dtype=np.uint8)
image[2:5, 2:5] = 255
ok, encoded = cv2.imencode(".jpg", image)
if not ok:
    raise SystemExit("jpeg encode failed")
payload = {
    "camera_id": "vDAG6",
    "frame_id": 300,
    "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
    "bboxes": [[1, 1, 3, 3, 1]],
}


class Request:
    def __init__(self):
        self.body = json.dumps(payload).encode()
        self.headers = {"state-location": "shared_memory", "dependent-state-location": ""}


import decode_diag
import handler


class Tracker:
    def sort_update(self, bboxes):
        return []

    def status_update(self, graph, camera_id, frame_id, image):
        return {"entering_vehicles": [], "leaving_vehicle": []}


handler.tgraph = object()
handler.vt = Tracker()
handler.VehicleTracking = Tracker
handler.trajectory_action = lambda frame_id, pred_ident, camera_id: {"action": "initialize"}
handler.get_previous_frame_state = lambda *args, **kwargs: (Tracker(), 4, {"waiting_time": 0, "already_available": 1})
handler.store_frame_state = lambda *args, **kwargs: (True, 4, {})

result = handler.handle(Request(), None)
print("STATUS", result.get("statusCode") if isinstance(result, dict) else type(result))
body = result.get("body") if isinstance(result, dict) else ""
text = body if isinstance(body, str) else ""
print("HAS_IMAGE_DECODING", "image_decoding" in text)
path = os.environ["DECODE_DIAG_PATH"]
rows = []
if os.path.exists(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
frames = [row for row in rows if row.get("kind") == "frame"]
print("FRAMES", len(frames), "ENABLED", decode_diag.ENABLED)
if not decode_diag.ENABLED:
    if frames:
        raise SystemExit("flag-off handler wrote a diagnostic frame")
    if result.get("statusCode") == 200 and "image_decoding" not in text:
        raise SystemExit("flag-off success lost image_decoding")
    print("FLAG_OFF_HANDLER_OK")
    raise SystemExit(0)
if not frames:
    raise SystemExit("handler did not flush a frame record")
row = frames[-1]
if row.get("camera_id") != "vDAG6" or row.get("frame_id") != 300:
    raise SystemExit("handler record identity mismatch %s" % row)
if not row.get("steps", {}).get("success_log") or row.get("inner") is None:
    raise SystemExit("handler record missing timed success log or inner bracket")
if not row.get("encoded_bytes") or not row.get("decoded_bytes") or len(row.get("shape") or []) != 3:
    raise SystemExit("handler size fields missing %s" % row)
if result.get("statusCode") == 200 and "image_decoding" not in text:
    raise SystemExit("successful response lost image_decoding")
print("HANDLER_CAPTURE_OK")
