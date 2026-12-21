"""Frame-level and lifecycle regressions. Worker tests require the local perception image."""
from types import SimpleNamespace
import json
import os

import numpy as np
import pytest

from steward.ego import estimator_plugins as plugins
from steward.ego import plugin_frame as frames
from steward.ego.estimator import Track
from steward.ego.server import _routes
from test_program_belief import runtime


@pytest.fixture
def robot(tmp_path):
    rt = runtime(tmp_path, "correct-egostate")
    rt.estimator.stamp = 1.
    try:
        yield rt
    finally:
        rt.plugins.close()


def candidate():
    return dict(centre=np.array([.4, .2, .75]), size=np.array([.08,.04,.02]), yaw=0.,
                probs={"unknown":.6}, seg=SimpleNamespace(points=np.array([[.4,.2,.75]]), border=False),
                footprint=.08, concave=False, deferred=False)


def track(ref):
    m = candidate()
    return Track(ref, m["probs"], m["centre"], np.ones(3)*.0001, 0., .01, m["size"], 3, 0., 1.)


def inputs():
    frame = dict(rgb=np.zeros((6,8,3), np.uint8), depth=np.full((6,8),.752,np.float32),
                 fovy=60., camera="head_camera", mask=np.ones((6,8)), header={"private":"never export"})
    return frame, dict(p=[0.,0.,0.], q=[1.,0.,0.,0.]), [candidate()], []


def output(**kw):
    return dict(skip=[], defer=[], costs=[], geometry=[], apart=[], notes=[]) | kw


def test_public_frame_and_discovery(robot,tmp_path):
    rt = runtime(tmp_path,"python-only")
    route = ("POST","/ego/estimator/plugin")
    assert route not in _routes(rt) and rt.estimator.plugins is None
    assert robot.control()["estimatorPlugins"] and "estimatorPlugins" not in rt.control()
    frame, cam, ds, pairs = inputs()
    meta, pixels = frames.capture(robot.estimator,frame,cam,ds,pairs,[],True)
    assert "private" not in json.dumps(meta) and "mask" not in meta
    assert np.all(np.frombuffer(pixels[6*8*3:], "<u2") == 752)
    assert robot.plugins.begin(frame,cam,ds,pairs) is None
    report = _routes(robot)[route]({},dict(action="inspect"))
    assert len(report["detections"]) == 1 and report["plugin"]["history_frames"] == 1
    assert "points" not in report["detections"][0]


@pytest.mark.parametrize("invalid", [
    dict(skip=[-1]), dict(defer=[True]), dict(costs=[[0,"e:99",.5]]), dict(costs=[[0,"e:1",2]]),
    dict(apart=[["e:1","w:secret"]]), dict(geometry=[[0,{"size_m":[.08,.04,0]}]]),
    dict(geometry=[[0,{"center_m":[.8,.2,.75]}]]), dict(geometry=[[0,{"yaw_deg":float("nan")}]]),
    dict(geometry=[[0,{"yaw_deg":50}]]), dict(notes=["x"*513]), dict(ego_updates=[]),
])
def test_bad_proposals_reject_the_entire_frame(robot, invalid):
    est=robot.estimator
    est.tracks["e:1"] = track("e:1")
    frame,cam,ds,_=inputs()
    meta,_=frames.capture(est,frame,cam,ds,[(.5,0,"e:1")],[],True)
    with pytest.raises(ValueError):
        frames.validate(meta,output(**invalid))


def test_native_pairs_geometry_and_protected_identity(robot,monkeypatch):
    est=robot.estimator
    a,b=track("e:1"),track("e:2")
    est.tracks.update({a.id:a,b.id:b})
    frame,cam,ds,_=inputs()
    pairs=[(.2,0,a.id),(.3,0,b.id)]
    meta,_=frames.capture(est,frame,cam,ds,pairs,[],True)
    decision=output(costs=[[0,b.id,-.2]],geometry=[[0,dict(center_m=[.41,.20,.75])]],
                    apart=[[a.id,0]])
    opts=frames.validate(meta,decision)
    monkeypatch.setattr(est,"_ingest_cloud",lambda t,*args:setattr(t,"observations",t.observations+1))
    monkeypatch.setattr("steward.ego.estimator._mixed_ranges",lambda *args:False)
    assert est._apply_cloud_pairs(ds,pairs,np.zeros(3),opts)=={b.id}
    assert b.pos[0] == .41 and a.pos[0] == .4
    robot.plugins.advice=opts
    robot.plugins.before_merge()
    est._merge_duplicates()
    est._merge_same_place(np.zeros(3))
    est._merge_same_spot()
    assert len(est.tracks)==2 and opts.blocked_merges
    robot.plugins.apart.clear()
    b.python_fields={"center_m":{"value":[.41,.20,.75]}}
    b.pos[0]=.4
    opts.apply(0,b,0)
    assert b.pos[0]==.4
    b.held=True
    meta,_=frames.capture(est,frame,cam,ds,pairs,[],True)
    locked=frames.validate(meta,output(skip=[0],costs=[[0,a.id,-.6]]))
    assert not locked.skip and not locked.costs


def test_test_update_rollback_stale_receipts_and_fallback(robot,monkeypatch):
    workers=[]
    class Fake:
        hooks=["on_track_create"]
        def __init__(self,source,image):
            self.source=source
            self.closed=False
            workers.append(self)
        def call(self,*args):
            if self.source=="invalid":
                return output(defer=[99])
            return output(defer=[0])
        def close(self):
            self.closed=True
    monkeypatch.setattr(plugins,"PluginProcess",Fake)
    monkeypatch.setattr(plugins,"resolve_image",lambda:("sha256:test","python"))
    pm=robot.plugins
    def op(action,**kw):
        return pm.command(dict(name="policy",action=action,**kw))
    pm.begin(*inputs())
    preview=op("test",source="A")
    assert preview["preview"][0]["proposals"]["defer"]==[0]
    assert not pm.worker and not robot.estimator.tracks
    a=op("install",source="A")
    live=pm.worker
    assert a["active"] and live is not workers[1] and workers[1].closed
    with pytest.raises(ValueError,match="already"):
        op("install",source="B")
    with pytest.raises(ValueError,match="index"):
        op("update",source="invalid")
    assert pm.worker is live and not live.closed
    op("update",source="B",revision=a["revision"])
    with pytest.raises(ValueError,match="changed"):
        op("remove",revision=a["revision"])
    assert op("rollback")["current"]==a["current"]
    robot.executor.current=SimpleNamespace(state="running")
    with pytest.raises(ValueError,match="active skill"):
        op("remove")
    robot.executor.current=None
    with pytest.raises(PermissionError,match="plugin changed"):
        robot._consume_receipt(dict(skill="pick",actionReviewRevision=robot.action_review.revision))
    pm.worker.source="invalid"
    assert pm.begin(*inputs()) is None and not pm.worker and "index" in pm.last_error
    assert not op("remove")["active"]
    op("install",source="C")
    robot._restart()
    assert not pm.history and not pm.worker and not pm.previous and robot.estimator.plugins is pm
    pm.close()
    assert all(w.closed for w in workers)


@pytest.mark.skipif(os.getenv("STEWARD_TEST_PLUGIN_DOCKER")!="1", reason="requires perception Docker image")
def test_real_worker_memory_deadline_and_events(robot):
    pm=robot.plugins
    src='''
def on_frame(ctx):
    assert ctx["depth_mm"][0,0]==752 and "mask" not in ctx
    assert ctx["detections"][0]["points"].shape==(1,3)
    count=ctx["state"].get("count",0)+int(ctx["fresh"])
    ctx["state"]["count"]=count
    return str(count)
def on_track_create(ctx,d):
    return ctx["state"]["count"]<2
def on_review(ctx,event):
    return event["reason"]
def on_grasp(ctx,event):
    return event["state"]
'''
    pm.command(dict(action="install",name="probe",source=src))
    pm.events.extend([dict(kind="grasp",state="success"),dict(kind="review",reason="failure")])
    out=pm.begin(*inputs())
    assert out.notes==["success","failure","1"] and not out.defer
    pm.finish()
    assert pm.begin(*inputs()).notes==["1"]
    pm.finish()
    robot.estimator.stamp+=1.
    out=pm.begin(*inputs())
    assert out.defer=={0} and out.notes==["2"]
    pm.finish()
    response=pm.command(dict(action="update",name="probe",source="""
def on_frame(ctx):
    if ctx['stamp']>2:
        while True: pass
"""))
    assert response["active"]
    robot.estimator.stamp=3.
    assert pm.begin(*inputs()) is None
    assert not pm.worker and "deadline" in pm.last_error
    assert pm.command(dict(action="rollback",name="probe"))["active"]
    assert pm.command(dict(action="remove",name="probe"))["active"] is False


@pytest.mark.skipif(os.getenv("STEWARD_TEST_PLUGIN_DOCKER")!="1", reason="requires perception Docker image")
def test_real_worker_all_proposals_and_invalid_update(robot):
    pm=robot.plugins
    rt=robot.estimator
    rt.tracks.update({"e:1":track("e:1"),"e:2":track("e:2")})
    frame,cam,ds,_=inputs()
    ds.extend([candidate(),candidate()])
    pairs=[(.25,0,"e:1"),(.30,0,"e:2")]
    assert pm.begin(frame,cam,ds,pairs) is None
    source="""
def on_detection(ctx, d):
    return np.bool_(d["index"] != 2)
def on_association(ctx, d, t, cost):
    if t["id"] == "e:2":
        return -.2
def on_track_create(ctx, d):
    return np.bool_(len(d["points"]) > 4)
def on_measurement(ctx, d, t):
    return {"center_m": np.asarray(d["center_m"]) + [0.,.001,0.]}
def on_merge(ctx):
    return [[0, "e:1"]]
"""
    pm.command(dict(action="install",name="all",source=source))
    out=pm.begin(frame,cam,ds,pairs)
    assert out.skip == {2} and out.defer == {1}
    assert out.costs == {(0,"e:2"):-.2} and out.apart == [[0,"e:1"]]
    assert out.geometry[0]["center_m"] == pytest.approx([.4,.201,.75])
    pm.finish()
    before=pm.worker
    with pytest.raises(ValueError,match="20 mm"):
        pm.command(dict(action="update", name="all",
                        source='def on_measurement(ctx,d,t): return {"center_m":[10,0,0]}'))
    assert before is pm.worker and pm.status()["active"]
