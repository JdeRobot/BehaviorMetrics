import pandas as pd

from utils.metrics_carla import get_collisions, get_lane_invasions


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
