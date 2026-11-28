"""MAX_AGE reaches both the tracklet object and Sort.

The frozen protocol sets MAX_AGE=50. The class must not ignore that value,
and a different explicit value must change the retirement boundary.
"""

import os

import numpy as np

os.environ["MAX_AGE"] = "2"
from event_func import VehicleTracking  # noqa: E402


def retire_after(max_age):
    os.environ["MAX_AGE"] = str(max_age)
    tracker = VehicleTracking()
    assert tracker.max_age == max_age
    assert tracker.mot_tracker.max_age == max_age
    tracker.sort_update(np.array([[0.0, 0.0, 20.0, 40.0]]))
    assert len(tracker.mot_tracker.trackers) == 1
    for _ in range(max_age):
        tracker.sort_update(np.empty((0, 4)))
        assert len(tracker.mot_tracker.trackers) == 1
    tracker.sort_update(np.empty((0, 4)))
    assert tracker.mot_tracker.trackers == []
    return tracker


def main():
    retire_after(2)
    os.environ["MAX_AGE"] = "50"
    protocol = VehicleTracking()
    assert protocol.max_age == 50 and protocol.mot_tracker.max_age == 50
    os.environ["MAX_AGE"] = "7"
    other = VehicleTracking()
    assert other.max_age == 7 and other.mot_tracker.max_age == 7
    print("max_age_retirement_passed")


if __name__ == "__main__":
    main()
