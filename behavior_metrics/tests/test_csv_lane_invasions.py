from io import StringIO
from unittest.mock import patch

import pytest

from utils import metrics_carla


@pytest.mark.parametrize("event, expected", [("", []), ("   ", []), ("Solid|Broken", [500.0])])
def test_csv_lane_invasions_ignore_empty_samples(event, expected):
    csv = StringIO(f"x,y,lane_invasion\n0,0,\n500,0,{event}\n1000,0,\n")
    with patch.object(
        metrics_carla,
        "get_position_deviation_and_effective_completed_distance",
        side_effect=lambda **kwargs: kwargs["experiment_metrics"],
    ) as plot:
        metrics = metrics_carla.get_metrics_python_api({}, csv, [], None, None)

    assert metrics["lane_invasions"] == len(expected)
    assert metrics["lane_invasions_per_km"] == len(expected)
    points = plot.call_args.kwargs["lane_invasion_checkpoints"]
    assert [point["pose.pose.position.x"] for point in points] == expected
