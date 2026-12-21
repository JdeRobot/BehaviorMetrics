import json

import numpy as np

from utils.metrics_carla import build_json_summary


def test_numpy_metrics_are_json_serializable():
    summary = build_json_summary({
        "collisions": np.int64(2),
        "average_speed": np.float32(4.5),
        "min_speed": np.float32(np.nan),
    })
    assert json.loads(json.dumps(summary, allow_nan=False)) == {
        "collisions": 2,
        "average_speed": 4.5,
        "min_speed": "N/A",
    }
