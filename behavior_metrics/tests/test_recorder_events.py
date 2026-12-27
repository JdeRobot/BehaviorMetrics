"""CSV sampling should not turn one callback into many infractions."""
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

from utils.controller_carla import ControllerCarla


def test_event_fields_are_consumed_once():
    controller = ControllerCarla.__new__(ControllerCarla)
    controller.csv_lock = threading.Lock()
    controller.world = Mock()
    controller.ego_vehicle = Mock()
    controller.ego_vehicle.get_velocity.return_value = SimpleNamespace(x=0, y=0, z=0)
    controller._last_lane_invasion = controller._last_collision_with = ""
    controller._last_collision_impulse = 0.0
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
