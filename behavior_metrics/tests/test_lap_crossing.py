from utils.metrics_carla import get_completed_laps


def test_lap_requires_leaving_and_returning_to_start():
    start = {"pose.pose.position.x": 0, "pose.pose.position.y": 0}
    away = {"pose.pose.position.x": 10, "pose.pose.position.y": 0}
    assert get_completed_laps([start] * 120, (0, 0)) == 0
    route = [start] + [away] * 60 + [start] * 120
    assert get_completed_laps(route, (0, 0)) == 1
    assert get_completed_laps(route + [away] * 60 + [start], (0, 0)) == 2
