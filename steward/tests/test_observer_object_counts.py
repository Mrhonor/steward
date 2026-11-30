"""A perceived wall and a perceived object compete only for truth of the same role."""
from types import SimpleNamespace

import pytest

from steward.assets.generators import printed_board
from steward.observer.observer import Observer


def observation(name, category, role, x, size=(0.2, 0.2, 0.2)):
    entity = printed_board(category=category).to_dict()
    entity.update(id=f"e:{name}", role=role)
    entity["pose"]["value"]["p"] = [x, 0.0, 0.0]
    entity["body"]["links"][0]["geometry"]["collision"][0]["size"] = list(size)
    return entity


def truth(name, category, x, size=(0.2, 0.2, 0.2)):
    return {"id": f"w:{name}", "category": category, "env": category == "wall",
            "center": [x, 0.0, 0.0], "size": list(size)}


def observer_with_truth(monkeypatch, targets, on_anomaly=None):
    world = SimpleNamespace(time=10.0, world_state=lambda: {"entities": [], "relations": []})
    observer = Observer(lambda: world, on_anomaly=on_anomaly)
    monkeypatch.setattr(observer, "_ground_truth", lambda robot_id: (targets, None))
    return observer


def ingest(observer, entities, stamp=10.0):
    return observer.ingest("w:robot-1", {"mode": "ego", "entities": entities,
                                        "relations": [], "stamp": stamp})


@pytest.mark.parametrize(("role", "seen", "actual", "hits", "fp", "recall", "accuracy", "walls"), [
    ("environment", "wall", "pill_bottle", 0, 0, 0.0, None, 0),
    ("object", "pill_bottle", "wall", 0, 1, None, None, 0),
    ("environment", "wall", "wall", 0, 0, None, None, 1),
    ("object", "cup", "cup", 1, 0, 1.0, 1.0, 0),
    ("object", "bowl", "cup", 1, 0, 1.0, 0.0, 0),
])
def test_same_position_matches_only_within_a_role(monkeypatch, role, seen, actual, hits,
                                                  fp, recall, accuracy, walls):
    observer = observer_with_truth(monkeypatch, [truth("target", actual, 0)])
    result = ingest(observer, [observation("seen", seen, role, 0)])
    assert result["falsePositives"] == fp
    assert result["matchedObjects"] == hits
    assert result["recall"] == recall
    assert result["categoryAccuracy"] == accuracy
    assert result["wallsMatched"] == walls
    assert result["matches"] == ({"e:seen": "w:target"} if hits or walls else {})


def test_a_wall_cannot_take_the_bottles_match(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("bottle", "pill_bottle", 0),
                                                truth("wall", "wall", -0.35)])
    result = ingest(observer, [observation("wall", "wall", "environment", -0.08),
                               observation("bottle", "pill_bottle", "object", 0.30)])
    assert result["matches"] == {"e:bottle": "w:bottle", "e:wall": "w:wall"}
    assert result["wallsMatched"] == result["matchedObjects"] == 1
    assert result["recall"] == result["categoryAccuracy"] == 1.0
    assert result["falsePositives"] == 0
    assert result["maxPositionErrorM"] == pytest.approx(0.30)


def test_only_matched_objects_contribute_to_quality_metrics(monkeypatch):
    observer = observer_with_truth(monkeypatch, [truth("cup", "cup", 0),
                                                truth("bottle", "pill_bottle", 2)])
    wall = observation("wall", "wall", "environment", 2.08, (3.6, 0.05, 1.6))
    cup = observation("cup", "cup", "object", 0.05, (0.3, 0.3, 0.2))
    # A 5 cm error with 5 cm standard deviation is one unit of squared normalized error.
    cup["pose"]["unc"] = {"kind": "gaussian", "cov": [0.0025 if i % 7 == 0 else 0.0 for i in range(36)]}
    wall["pose"]["unc"] = cup["pose"]["unc"]
    result = ingest(observer, [wall, cup])
    assert result["matches"] == {"e:cup": "w:cup"}
    assert result["matchedObjects"] == 1 and result["falsePositives"] == 0
    assert result["recall"] == 0.5 and result["categoryAccuracy"] == 1.0
    assert result["meanPositionErrorM"] == result["maxPositionErrorM"] == 0.05
    assert result["meanSizeErrorM"] == 0.0
    assert result["meanNees3"] == 1.0


@pytest.mark.parametrize(("length", "age", "real_box", "expected"), [
    (1.0, 0.0, False, True),
    (0.99, 0.0, False, False),
    (1.0, 6.0, False, False),
    (1.0, 0.0, True, False),
])
def test_a_box_beside_a_wall_uses_its_own_match_for_phantom_alerts(
        monkeypatch, length, age, real_box, expected):
    size = (length, 0.5, 0.5)
    targets = [truth("wall", "wall", 0.1, (0.1, 3.0, 2.0))]
    if real_box:
        targets.append(truth("box", "box", 0, size))
    reports = []
    observer = observer_with_truth(monkeypatch, targets, lambda robot, fault: reports.append(fault["key"]))
    box = observation("box", "box", "object", 0, size)
    for frame, stamp in enumerate((10.0, 11.0, 12.0, 13.0), 1):
        box["pose"]["t"] = stamp - age
        result = ingest(observer, [box], stamp)
        assert [a["key"] for a in result.get("anomalies", [])] == (["phantom:e:box"] if expected else [])
        assert reports == (["phantom:e:box"] if expected and frame >= 3 else [])
