"""CSV sampling should not turn one callback into many infractions."""
import csv
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

from utils.controller_carla import ControllerCarla


def _recorder():
    controller = ControllerCarla.__new__(ControllerCarla)
    controller.csv_lock = threading.Lock()
    controller.world = Mock()
    controller.ego_vehicle = Mock()
    controller.ego_vehicle.get_velocity.return_value = SimpleNamespace(x=0, y=0, z=0)
    controller._last_lane_invasion = controller._last_collision_with = ""
    controller._last_collision_impulse = 0.0
    return controller


def test_event_fields_are_consumed_once():
    controller = _recorder()
    ref = weakref.ref(controller)
    collision = SimpleNamespace(
        normal_impulse=SimpleNamespace(x=3, y=4, z=0),
        other_actor=SimpleNamespace(type_id="vehicle.test"),
    )
    lane = SimpleNamespace(crossed_lane_markings=[SimpleNamespace(type="Solid")])

    def sample():
        row = dict(zip(controller._metrics_headers(), controller._sample_row()))
        return row["collision_impulse"], row["collision_with"], row["lane_invasion"]

    controller._on_collision(ref, collision)
    controller._on_lane_invasion(ref, lane)
    assert sample() == (5.0, "vehicle.test", "Solid")
    assert sample() == (0.0, "", "")
    controller._on_lane_invasion(ref, lane)
    assert sample() == (0.0, "", "Solid")


def test_tick_records_events_across_sample_boundary(tmp_path):
    """A callback after the snapshot must survive the preceding row's write."""
    controller = _recorder()
    ref = weakref.ref(controller)
    lane = SimpleNamespace(crossed_lane_markings=[SimpleNamespace(type="Broken")])
    collision = SimpleNamespace(
        normal_impulse=SimpleNamespace(x=0, y=0, z=7),
        other_actor=SimpleNamespace(type_id="vehicle.test"),
    )
    # Nothing from before recording should appear in the first tick.
    controller._on_collision(ref, collision)
    controller._on_lane_invasion(ref, lane)
    controller.time_str = "run"
    controller._csv_open(tmp_path)
    try:
        controller._on_tick_cb(None)
        controller._on_lane_invasion(ref, lane)
        pending_row = controller._sample_row()
        # Deterministic interleaving of the two callbacks with the tick handler.
        controller._on_collision(ref, collision)
        controller._on_lane_invasion(ref, lane)
        controller._csv_append(pending_row)
        controller._on_tick_cb(None)
        controller._on_tick_cb(None)
    finally:
        controller._csv_close()

    with open(controller.csv_path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["lane_invasion"] for row in rows] == ["", "Broken", "Broken", ""]
    assert [row["collision_with"] for row in rows] == ["", "", "vehicle.test", ""]
    assert [float(row["collision_impulse"]) for row in rows] == [0, 0, 7, 0]
