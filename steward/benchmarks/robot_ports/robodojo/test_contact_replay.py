"""Check X5 target ordering, strict placement and pressure-limited contact rows."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from dojo_goal import Goal
from dojo_tasks import sorting_order


def test_demonstration_order_reads_only_literal_label_lists(tmp_path):
    path = tmp_path / "layout.pkl"
    data = {"joint_path": [[{"position": [1., 2.]}]],
            "target_label": ["t3", "t1", "t4", "t2", "t0"],
            "aim_label": ["aim0", "aim4", "aim3", "aim1", "aim2"]}
    path.write_bytes(pickle.dumps(data, protocol=4))
    assert sorting_order(path) == [[3, 1, 4, 2, 0], [0, 4, 3, 1, 2]]
    for invalid in (["t0"]*5, list(range(5)), {"t0": True}):
        path.write_bytes(pickle.dumps(dict(data, target_label=invalid)))
        with pytest.raises(ValueError):
            sorting_order(path)


def test_sorting_requires_demo_and_the_recorded_prefix():
    goal = Goal("imitate_sorting_sequence", {}, orders=([2, 1, 4, 0, 3], [2, 1, 4, 0, 3]))
    placed = {"t2"}
    goal.in_basket = lambda name, basket: name in placed
    goal.turn = 5
    assert not goal.evaluate() and goal.stage == 0
    placed.update(f"aim{i}" for i in range(5))
    assert not goal.evaluate() and goal.stage == 1
    placed.add("t3")
    assert not goal.evaluate() and goal.stage == 1
    placed.remove("t3")
    for i, index in enumerate([1, 4, 0, 3], 2):
        placed.add(f"t{index}")
        assert goal.evaluate() == (i == 5)
        assert goal.stage == i


def test_container_requires_root_above_floor_and_whole_bottle_inside_rim():
    items = {name: SimpleNamespace(half=np.full(3, half), center=np.zeros(3))
             for name, half in (("dustbin", .25), ("bottle0", .04))}
    goal = Goal("put_bottles_into_dustbin", items)
    point = np.array([.22, 0., -.2])
    goal.p = lambda k: point if k == "bottle0" else np.zeros(3)
    goal.r = lambda k: np.eye(3)
    assert goal.in_basket("bottle0", "dustbin") and not goal.evaluate()
    point[0] = .20
    assert goal.evaluate()
    point[2] = -.22
    assert not goal.evaluate()
    point[2] = -.25
    assert not goal.in_basket("bottle0", "dustbin")


def test_lift_violation_cannot_be_undone_by_dropping_the_distractor():
    goal = Goal("general_pickup", {"target": None, "distractor": None})
    heights = {"target": 0., "distractor": .051}
    goal.raised = heights.get
    assert not goal.evaluate()
    heights.update(target=.11, distractor=0.)
    assert not goal.evaluate()


def test_pad_rows_require_opposing_pressure_and_release_with_either_finger():
    mj = pytest.importorskip("mujoco")
    from npu_constraints import PadFriction, pack

    fingers = "".join(f'<body name="{side}_link{j}" pos="{x} {y} 0">'
                      f'<joint name="{side}_joint{j}" type="slide" axis="0 {sign} 0"/>'
                      '<geom type="box" size=".01 .005 .01" mass=".06"/></body>'
                      for side, x in (("L", 0), ("R", .5))
                      for j, y, sign in ((7, .0149, 1), (8, -.0149, -1)))
    drives = "".join(f'<position name="{s}_joint{j}" joint="{s}_joint{j}" kp="100"/>'
                     for s in "LR" for j in "78")
    model = mj.MjModel.from_xml_string(f"""
      <mujoco><option timestep=".004" jacobian="dense" cone="pyramidal"/>
        <worldbody><site name="L"/><site name="R"/>{fingers}
          <body><freejoint/><geom type="box" size=".01 .01 .01" mass=".05"/></body>
          <body name="round" pos="1 0 0"><freejoint/><geom type="cylinder" size=".02 .04"/></body>
        </worldbody><actuator>{drives}</actuator>
      </mujoco>""")
    data = mj.MjData(model)
    pads = PadFriction(model)
    assert model.body('round').id not in pads.free
    data.ctrl[:2] = [-.02, -.01]
    mj.mj_forward(model, data)
    patch = pads.rows(model, data)
    assert patch[0].shape == (5, model.nv)
    np.testing.assert_allclose(patch[1], [1., 1., .012, .012, .012])
    assert len(pack(model, data, patch)) > len(pack(model, data))
    data.ctrl[0] = .01
    mj.mj_forward(model, data)
    assert pads.rows(model, data) is None
    data.ctrl[0] = -.04
    data.qpos[0] = .02
    mj.mj_forward(model, data)
    assert pads.rows(model, data) is None
