"""Regression for the frame-420 publication failure.

A predecessor-read failure must leave no replacement state. An overlapping
retry must not publish a conflicting lineage or leave a successor reading
the fresh trajectory. A smaller continuation of the same lineage is legal.
"""

import threading
import time
import unittest

import redis

from frame_identity import (
    classify_get,
    new_lineage,
    predecessor_acceptable,
    publish_state,
    read_predecessor,
    state_key,
    ident_key,
)

REDIS_HOST = "128.110.217.156"
RUN = "reg-commit"
CAMERA = "ident-test"


class ClassifyGetTest(unittest.TestCase):
    def test_nil_is_missing_not_an_error(self):
        self.assertEqual(classify_get(None), "missing")
        self.assertEqual(classify_get(b""), "empty")
        self.assertEqual(classify_get(b"abc"), "value")
        self.assertEqual(classify_get(None, RuntimeError("reset")), "error")


class PublishRulesTest(unittest.TestCase):
    def setUp(self):
        self.client = redis.Redis(
            host=REDIS_HOST, port=6379, socket_timeout=2, decode_responses=False
        )
        self.client.ping()
        self.client.delete(state_key(RUN, CAMERA, 419), ident_key(RUN, CAMERA, 419))
        self.client.delete(state_key(RUN, CAMERA, 420), ident_key(RUN, CAMERA, 420))
        self.client.delete(state_key(RUN, CAMERA, 421), ident_key(RUN, CAMERA, 421))
        self.client.delete(state_key(RUN, CAMERA, 10), ident_key(RUN, CAMERA, 10))
        self.client.delete(state_key(RUN, CAMERA, 11), ident_key(RUN, CAMERA, 11))

    def tearDown(self):
        for frame in (10, 11, 419, 420, 421):
            self.client.delete(state_key(RUN, CAMERA, frame), ident_key(RUN, CAMERA, frame))

    def test_failed_predecessor_read_publishes_nothing(self):
        published, reason = publish_state(
            self.client, RUN, CAMERA, 420, b"fresh-trajectory", 419, new_lineage(), True
        )
        self.assertFalse(published)
        self.assertEqual(reason, "unexpected_init")
        self.assertIsNone(self.client.get(state_key(RUN, CAMERA, 420)))
        self.assertIsNone(self.client.get(ident_key(RUN, CAMERA, 420)))

    def test_overlapping_retry_does_not_publish_a_conflicting_lineage(self):
        lineage = new_lineage()
        ok, reason = publish_state(
            self.client, RUN, CAMERA, 419, b"y" * 9000, 418, lineage, False
        )
        self.assertTrue(ok, reason)
        started = threading.Event()
        results = {}

        def illegal_attempt():
            started.set()
            # Stay active while the retry publishes, then try to publish
            # the fresh trajectory that the killed attempt used to write.
            time.sleep(0.2)
            results["illegal"] = publish_state(
                self.client, RUN, CAMERA, 420, b"fresh", 419, new_lineage(), True
            )

        def retry_attempt():
            started.wait(1)
            results["retry"] = publish_state(
                self.client, RUN, CAMERA, 420, b"correct-continuation", 419, lineage, False
            )

        threads = [
            threading.Thread(target=illegal_attempt),
            threading.Thread(target=retry_attempt),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(2)

        self.assertEqual(results["illegal"], (False, "unexpected_init"))
        self.assertTrue(results["retry"][0], results["retry"])
        payload, ident, get_class, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertEqual(get_class, "value")
        self.assertEqual(decision, "ok")
        self.assertEqual(payload, b"correct-continuation")
        self.assertEqual(ident["lineage"], lineage)
        self.assertFalse(ident["init"])
        self.assertEqual(ident["pred_frame"], 419)

        # A late conflicting attempt, still active after the commit, cannot
        # replace that lineage.
        late_ok, late_reason = publish_state(
            self.client, RUN, CAMERA, 420, b"other-lineage", 419, new_lineage(), False
        )
        self.assertFalse(late_ok)
        self.assertEqual(late_reason, "conflict")
        payload, ident, _, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertEqual(decision, "ok")
        self.assertEqual(payload, b"correct-continuation")
        self.assertEqual(ident["lineage"], lineage)

    def test_committed_version_is_not_replaced_by_a_same_identity_retry(self):
        lineage = new_lineage()
        first, reason = publish_state(
            self.client, RUN, CAMERA, 420, b"committed-v1", 419, lineage, False
        )
        self.assertTrue(first, reason)
        # The successor can already read this version.
        payload, ident, _, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertEqual(decision, "ok")
        self.assertEqual(payload, b"committed-v1")

        again, same_reason = publish_state(
            self.client, RUN, CAMERA, 420, b"committed-v1", 419, lineage, False
        )
        self.assertTrue(again)
        self.assertEqual(same_reason, "already_committed")

        changed, diff_reason = publish_state(
            self.client, RUN, CAMERA, 420, b"committed-v2", 419, lineage, False
        )
        self.assertFalse(changed)
        self.assertEqual(diff_reason, "committed_payload_differs")
        payload, ident, _, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertEqual(decision, "ok")
        self.assertEqual(payload, b"committed-v1")
        self.assertEqual(ident["lineage"], lineage)
        self.assertEqual(ident["camera"], CAMERA)
        self.assertEqual(ident["frame"], 420)
        self.assertEqual(ident["pred_frame"], 419)

    def test_reader_rejects_a_small_first_illegal_publish(self):
        lineage = new_lineage()
        publish_state(self.client, RUN, CAMERA, 419, b"pred", 418, lineage, False)
        # Bypass the guard the way a late writer would if it ignored the rule,
        # then show the reader still will not hand that object to a successor.
        illegal = f"{CAMERA}|420|419|{new_lineage()}|1"
        self.client.set(state_key(RUN, CAMERA, 420), b"small-fresh")
        self.client.set(ident_key(RUN, CAMERA, 420), illegal)
        payload, ident, get_class, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertIsNone(payload)
        self.assertEqual(get_class, "value")
        self.assertEqual(decision, "unexpected_init")
        ok, _ = predecessor_acceptable(ident, CAMERA, 420)
        self.assertFalse(ok)

        published, reason = publish_state(
            self.client, RUN, CAMERA, 420, b"correct-later", 419, lineage, False
        )
        self.assertTrue(published, reason)
        self.assertEqual(reason, "replaced_unexpected_init")
        payload, ident, _, decision = read_predecessor(self.client, RUN, CAMERA, 420)
        self.assertEqual(decision, "ok")
        self.assertEqual(payload, b"correct-later")
        self.assertEqual(ident["lineage"], lineage)

    def test_legitimate_shrinkage_keeps_the_lineage(self):
        lineage = new_lineage()
        large = b"L" * 5000
        small = b"S" * 40
        self.assertTrue(publish_state(self.client, RUN, CAMERA, 10, large, 9, lineage, False)[0])
        published, reason = publish_state(
            self.client, RUN, CAMERA, 11, small, 10, lineage, False
        )
        self.assertTrue(published, reason)
        payload, ident, _, decision = read_predecessor(self.client, RUN, CAMERA, 11)
        self.assertEqual(decision, "ok")
        self.assertLess(len(payload), len(large))
        self.assertEqual(ident["lineage"], lineage)
        self.assertEqual(ident["pred_frame"], 10)
        self.assertFalse(ident["init"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
