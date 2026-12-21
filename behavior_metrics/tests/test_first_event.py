from types import SimpleNamespace

import pandas as pd

from utils.metrics_carla import _safety_events, get_collisions, get_lane_invasions


def test_first_event_at_origin_counts_once():
    checkpoints = pd.DataFrame({
        "Time": [0.1, 0.2],
        "pose.pose.position.x": [0.0, 0.1],
        "pose.pose.position.y": [0.0, 0.0],
    })
    events = [{"Time": t, "other_actor_id": 7} for t in (0.1, 0.2)]
    collisions, _ = get_collisions({}, events, checkpoints)
    lanes, _ = get_lane_invasions({}, events, checkpoints)
    assert collisions["collisions"] == 1
    assert collisions["collision_actor_ids"] == [7]
    assert lanes["lane_invasions"] == 1


def test_collision_topic_preserves_time_and_actor_without_lane_events():
    for topic in ("/carla/ego_vehicle/collision", "carla/ego_vehicle/collision"):
        messages = {topic: [SimpleNamespace(other_actor_id=7)]}
        collisions, lanes = _safety_events(messages, {topic: [2.5]})
        assert collisions == [{"Time": 2.5, "other_actor_id": 7}]
        assert lanes == []


def test_separated_events_match_distinct_odometry_samples():
    topic = "/carla/ego_vehicle/collision"
    lane = "/carla/ego_vehicle/lane_invasion"
    messages = {topic: [SimpleNamespace(other_actor_id=i) for i in (7, 9)]}
    collisions, lanes = _safety_events(messages, {topic: [0.1, 2.1], lane: [0.1, 2.1]})
    checkpoints = pd.DataFrame({
        "Time": [0.0, 2.0],
        "pose.pose.position.x": [0.0, 3.0],
        "pose.pose.position.y": [0.0, 0.0],
    })
    metrics, _ = get_collisions({}, collisions, checkpoints)
    metrics, _ = get_lane_invasions(metrics, lanes, checkpoints)
    assert metrics["collision_actor_ids"] == [7, 9]
    assert metrics["lane_invasions"] == 2
