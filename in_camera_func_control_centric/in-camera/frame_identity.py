"""Identity rules for a Redis trajectory frame.

A stored frame is accepted only when its camera, frame number, predecessor
frame, and lineage agree. An initialization is legal only for logical frame
0. Every later frame must consume that predecessor. Size is not part of the
decision: a later frame may be smaller when a tracklet retires.
"""

import uuid

# camera|frame|pred_frame|lineage|init
_IDENT_FIELDS = 5

_PUBLISH_LUA = """
local payload = ARGV[1]
local ident = ARGV[2]
local camera, frame, pred, lineage, init = string.match(ident, "([^|]*)|([^|]*)|([^|]*)|([^|]*)|([^|]*)")
if not camera or camera == "" or not lineage or lineage == "" then
  return {0, "bad_identity"}
end
local frame_n = tonumber(frame)
if init == "1" and frame_n > 0 then
  return {0, "unexpected_init"}
end
local existing = redis.call("GET", KEYS[2])
if existing then
  local oc, ofr, op, ol, oi = string.match(existing, "([^|]*)|([^|]*)|([^|]*)|([^|]*)|([^|]*)")
  if oc == camera and ofr == frame and op == pred and ol == lineage and oi == init then
    local current = redis.call("GET", KEYS[1])
    if current == payload then
      return {1, "already_committed"}
    end
    return {0, "committed_payload_differs"}
  end
  local old_frame = tonumber(ofr)
  if oi == "1" and old_frame > 0 and init == "0" and oc == camera and ofr == frame then
    redis.call("SET", KEYS[1], payload)
    redis.call("SET", KEYS[2], ident)
    return {1, "replaced_unexpected_init"}
  end
  return {0, "conflict"}
end
redis.call("SET", KEYS[1], payload)
redis.call("SET", KEYS[2], ident)
return {1, "published"}
"""


def new_lineage():
    return uuid.uuid4().hex


def trajectory_action(frame_id, pred_ident, camera_id):
    """Decide whether this logical frame initializes or continues.

    Frame 0 is the only initialization. A later frame continues the
    predecessor's lineage. A missing or rejected predecessor is unavailable
    and must not create another tracker.
    """
    frame_id = int(frame_id)
    if frame_id <= 0:
        return {"action": "initialize", "pred_frame": -1, "init": True}
    acceptable, why = predecessor_acceptable(pred_ident, camera_id, frame_id - 1)
    if not acceptable:
        return {
            "action": "unavailable",
            "pred_frame": frame_id - 1,
            "reason": why,
            "init": False,
        }
    return {
        "action": "continue",
        "lineage": pred_ident["lineage"],
        "pred_frame": frame_id - 1,
        "init": False,
    }


def state_key(run_id, camera_id, frame_id):
    frame = int(frame_id)
    if run_id:
        return f"incamera:{run_id}:{camera_id}:{frame}"
    return f"incamera:{camera_id}:{frame}"


def ident_key(run_id, camera_id, frame_id):
    return state_key(run_id, camera_id, frame_id) + ":ident"


def format_ident(camera_id, frame_id, pred_frame, lineage, init):
    flag = "1" if init else "0"
    return f"{camera_id}|{int(frame_id)}|{int(pred_frame)}|{lineage}|{flag}"


def parse_ident(raw):
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    parts = raw.split("|")
    if len(parts) != _IDENT_FIELDS or not parts[0] or not parts[3]:
        return None
    return {
        "camera": parts[0],
        "frame": int(parts[1]),
        "pred_frame": int(parts[2]),
        "lineage": parts[3],
        "init": parts[4] == "1",
    }


def classify_get(value, error=None):
    """Classify one predecessor GET.

    redis-py returns None for a nil bulk reply. An exception is a transport
    or protocol error. Empty bytes are a present but empty value, which this
    trajectory never writes.
    """
    if error is not None:
        return "error"
    if value is None:
        return "missing"
    if value == b"":
        return "empty"
    return "value"


def predecessor_acceptable(ident, camera_id, expected_frame):
    """Whether ident may be used as the predecessor of the next frame."""
    expected_frame = int(expected_frame)
    if ident is None:
        return False, "missing_identity"
    if ident["camera"] != camera_id or ident["frame"] != expected_frame:
        return False, "identity_mismatch"
    if ident["init"] and expected_frame > 0:
        return False, "unexpected_init"
    if expected_frame > 0 and ident["pred_frame"] != expected_frame - 1:
        return False, "predecessor_version_mismatch"
    if not ident["lineage"]:
        return False, "missing_lineage"
    return True, "ok"


def publish_state(client, run_id, camera_id, frame_id, payload, pred_frame, lineage, init):
    """Publish payload and its identity in one Redis script, or leave them unchanged.

    The script is atomic. A committed identity is not rewritten, including
    when a later attempt has the same camera, frame, predecessor, and lineage
    but a different payload. An unexpected initialization is not written.
    A different lineage does not replace a committed identity, except to
    repair an illegal initialization.
    """
    if init and int(frame_id) > 0:
        return False, "unexpected_init"
    if not lineage:
        return False, "bad_identity"
    ident = format_ident(camera_id, frame_id, pred_frame, lineage, init)
    result = client.eval(
        _PUBLISH_LUA,
        2,
        state_key(run_id, camera_id, frame_id),
        ident_key(run_id, camera_id, frame_id),
        payload,
        ident,
    )
    published = int(result[0]) == 1
    reason = result[1]
    if isinstance(reason, bytes):
        reason = reason.decode("utf-8")
    return published, reason


def read_predecessor(client, run_id, camera_id, expected_frame):
    """Return (payload, ident, get_class, decision).

    A present payload with an unexpected initialization is not returned
    as a usable predecessor. The caller keeps waiting or fails closed.
    """
    key = state_key(run_id, camera_id, expected_frame)
    try:
        payload = client.get(key)
    except Exception as exc:
        return None, None, classify_get(None, exc), "error"
    get_class = classify_get(payload)
    if get_class != "value":
        return None, None, get_class, get_class
    ident = parse_ident(client.get(ident_key(run_id, camera_id, expected_frame)))
    ok, decision = predecessor_acceptable(ident, camera_id, expected_frame)
    if not ok:
        return None, ident, get_class, decision
    return payload, ident, get_class, "ok"
