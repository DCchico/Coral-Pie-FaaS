"""Frame 0 is the only Track initialization.

Frame 1 must consume frame 0. A missing frame 0 is a failure, including
after a cell reset deletes that camera's Redis keys or shared-memory names.
"""

import unittest

from frame_identity import format_ident, predecessor_acceptable, trajectory_action

CAMERA = "camera_reset"
LINEAGE = "lineage-frame0"


def frame0_ident():
    return {
        "camera": CAMERA,
        "frame": 0,
        "pred_frame": -1,
        "lineage": LINEAGE,
        "init": True,
    }


class TrajectoryActionTest(unittest.TestCase):
    def test_only_frame_zero_initializes(self):
        decision = trajectory_action(0, None, CAMERA)
        self.assertEqual(decision["action"], "initialize")
        self.assertEqual(decision["pred_frame"], -1)
        self.assertTrue(decision["init"])

    def test_frame_one_continues_frame_zero(self):
        decision = trajectory_action(1, frame0_ident(), CAMERA)
        self.assertEqual(decision["action"], "continue")
        self.assertEqual(decision["lineage"], LINEAGE)
        self.assertEqual(decision["pred_frame"], 0)
        self.assertFalse(decision["init"])

    def test_frame_one_without_frame_zero_is_unavailable(self):
        decision = trajectory_action(1, None, CAMERA)
        self.assertEqual(decision["action"], "unavailable")
        self.assertEqual(decision["reason"], "missing_identity")
        self.assertEqual(decision["pred_frame"], 0)

    def test_frame_two_keeps_the_same_lineage(self):
        frame1 = {
            "camera": CAMERA,
            "frame": 1,
            "pred_frame": 0,
            "lineage": LINEAGE,
            "init": False,
        }
        decision = trajectory_action(2, frame1, CAMERA)
        self.assertEqual(decision["action"], "continue")
        self.assertEqual(decision["lineage"], LINEAGE)
        self.assertEqual(decision["pred_frame"], 1)

    def test_an_initialized_frame_one_is_not_a_predecessor(self):
        illegal = {
            "camera": CAMERA,
            "frame": 1,
            "pred_frame": -1,
            "lineage": "other",
            "init": True,
        }
        ok, reason = predecessor_acceptable(illegal, CAMERA, 1)
        self.assertFalse(ok)
        self.assertEqual(reason, "unexpected_init")
        decision = trajectory_action(2, illegal, CAMERA)
        self.assertEqual(decision["action"], "unavailable")

    def test_publish_guard_rejects_frame_one_initialization(self):
        from frame_identity import publish_state

        class Boom:
            def eval(self, *args, **kwargs):
                raise AssertionError("redis was called for an illegal initialization")

        published, reason = publish_state(Boom(), "run", CAMERA, 1, b"fresh", -1, "new", True)
        self.assertFalse(published)
        self.assertEqual(reason, "unexpected_init")

    def test_owned_reset_names_are_camera_specific(self):
        # A later run of the same camera must delete these names before frame 0.
        # Leaving them would let frame 1 consume the previous run.
        redis_state = f"incamera:{CAMERA}:0"
        redis_ident = redis_state + ":ident"
        shm = f"vt_{CAMERA}"
        sem = f"sem.vt_{CAMERA}_0_sem"
        self.assertIn(CAMERA, redis_state)
        self.assertIn(CAMERA, shm)
        self.assertNotEqual(format_ident(CAMERA, 0, -1, LINEAGE, True), format_ident("other", 0, -1, LINEAGE, True))
        self.assertTrue(redis_ident.endswith(":ident"))
        self.assertTrue(sem.startswith("sem.vt_"))


if __name__ == "__main__":
    unittest.main()
