"""Offline smoke test using a fresh Steward simulator, public HTTP and real Docker workers."""
from pathlib import Path
import sys
import json
import os
import math
import socket
import signal
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
run = Path(sys.argv[1]).resolve()
port = int(sys.argv[2])
run.mkdir(exist_ok=False, parents=True)
for number in range(port,port+3):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",number))


def call(path, obj=None, *, offset=2):
    req = urllib.request.Request(f"http://127.0.0.1:{port+offset}"+path,
        data=json.dumps(obj).encode() if obj is not None else None,
        headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=150) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(str(exc)+" "+exc.read().decode()[:450]) from exc


def plugin(action, **kw):
    return call("/ego/estimator/plugin", {"action":action, **kw})


def nav(x,y,yaw):
    receipt=call("/ego/predict",dict(skill="navigate", params=dict(x=x,y=y,yaw=yaw)))
    print("plan",receipt["id"],receipt["feasible"],receipt["issues"],receipt["plan"].get("path"), flush=True)
    assert receipt["feasible"]
    state=call("/skill/run",dict(receipt=receipt["id"]))
    job=call("/skill/wait",dict(job=state["id"],timeoutS=120))
    print("job",job["id"],job["state"],job.get("message"),job.get("log"),flush=True)
    status=plugin("status")
    print("hooks",status["runtime"],status["stats"],flush=True)
    return job


BUNDLE = """
def on_estimate(ctx):
    assert ctx['depth_mm'].dtype == np.uint16
    assert ctx['rgb'].shape[:2] == ctx['depth_mm'].shape
    assert 'mask' not in ctx and 'header' not in ctx
    # Count actual sensor exposures across callbacks.
    m=ctx['state']
    m['observed']=m.get('observed',0)+1
    m['valid']=int((ctx['depth_mm']>0).sum())
    return {'obstacles':[]}

def on_plan(ctx):
    assert ctx['state']['observed']>=1 and ctx['state']['valid']>0
    if ctx['skill']=='navigate' and not ctx['state'].get('changed'):
        x,y=ctx['params']['x'],ctx['params']['y']
        p=ctx['robot']['odometry']
        return {'via':[[(p['x']+x)/2,(p['y']+y)/2-0.18]]}

def on_motion(ctx):
    m=ctx['state']
    if not ctx['execution'].get('preview'):
        e=ctx['execution']
        assert e['auto_replan'] and e['stage'] and e['base_motion'] in ('unknown','turn','translate')
        if e['base_motion']=='translate':
            assert len(e['target_xy'])==2 and 'target_yaw' in e
        dt=ctx['stamp']-e['started']
        if dt>0.45 and not m.get('changed'):
            m['changed']=True
            return {'action':'replan','reason':'replace via points on a later exposure'}
        if not m.get('changed'):
            return {'action':'slow_down','scale':0.6}
    return {'action':'continue'}
"""
PAUSE = """
def on_motion(ctx):
    if not ctx['execution'].get('preview') and ctx['stamp']-ctx['execution']['started']>.3:
        return {'action':'pause','reason':'exposure checkpoint'}
"""


def review_interruption(job):
    """An interrupted tracked motion requires fresh evidence before another drive."""
    receipt = call("/ego/predict", dict(skill="navigate", params=dict(x=-3.78, y=1.43, yaw=1.57)))
    assert not receipt["feasible"] and "Python review" in str(receipt["issues"]), receipt
    program = """
import json
import numpy as np

with np.load(DATA / 'f0.npz', allow_pickle=False) as frame:
    ticket = json.loads(str(frame['action_review_json']))
    motion = json.loads(str(frame['last_motion_json']))
    assert ticket['skill'] == 'navigate' and ticket['job'] == motion['job']
    xy = frame['T_odom_camera'][:2, 3]
    target = [ticket['params'][k] for k in ('x', 'y')]
    gap = float(np.linalg.norm(xy - target))
    d = frame['depth_mm']
    h, w = d.shape
    x0, y0, x1, y1 = w//3, h//3, 2*w//3, 2*h//3
    patch = d[y0:y1, x0:x1]
    valid = patch[patch > 0]
    assert valid.size
    if motion['state'] == 'stopped':
        assert 'exposure checkpoint' in motion['message'] and gap > 1.0
        finding = f'Paused short of goal. Camera to goal XY gap {gap:.2f} m'
    else:
        assert motion['state'] == 'failed' and ticket['reason'] == 'skill_failed'
        detail = motion['detail']
        delta = float(np.linalg.norm(np.array(detail['actualXYM']) - target))
        assert abs(delta - detail['deltaXYM']) < 1e-6
        assert delta > detail['limitM'] or detail['deltaYawRad'] > detail['limitYawRad']
        finding = f'Odometry missed goal by {delta:.4f} m and {detail["deltaYawRad"]:.4f} rad'
    depth = float(np.median(valid))
    result = dict(job=motion['job'], action_review=dict(
        id=ticket['id'], verdict='confirmed', roi=[x0,y0,x1,y1], depth_median_mm=depth,
        finding=f'{finding}, central depth {depth:.0f} mm.'))
"""
    reply = call("/ego/perception/python", dict(source=program))
    assert reply["ok"], reply.get("error")
    assert reply["result"]["job"] == job["id"]
    assert reply["action_review"]["status"] == "resolved"
    print("Python review", reply["result"]["action_review"]["finding"], flush=True)


def place_contract():
    """Controller test only. Replay measured input from the Codex seed-0 episode on the source table."""
    observer = """
def on_motion(ctx):
    e=ctx['execution']
    return {'action':'continue','reason':e['stage']+' '+e['base_motion']}
"""
    plugin("install",name="trace",source=observer,revision=0)
    # Replay only the sensor-derived launch measurements. No WCA object poses feed the planner.
    measurements = [
        dict(key='source_wood_table',label='table',center_m=[-2.61335,-.1389,.7499],
             size_m=[1.1981,.8048,.045],yaw_deg=0,sigma_m=.012,confidence=.96),
        dict(key='delivery_red_bowl',label='bowl',center_m=[-2.79292,-.14006,.78059],
             size_m=[.11565,.11565,.06138],sigma_m=.012,confidence=.97),
        dict(key='destination_white_plate',label='plate',center_m=[2.52261,.21454,.76989],
             size_m=[.30482,.30482,.02081],sigma_m=.012,confidence=.97,affordances=['surface']),
    ]
    def publish(rows):
        reply=call('/ego/perception/python',dict(source="result="+repr(dict(ego_updates=rows))))
        assert reply['ok'],reply.get('error')
        return reply['writes']

    assert nav(-2.498,-1.65,1.57)['state']=='succeeded'
    table,bowl,plate=publish(measurements)
    def predict(skill,**params):
        return call('/ego/predict',dict(skill=skill,params=params))

    def execute(receipt):
        print('admission',receipt['skill'],receipt['issues'],flush=True)
        assert receipt['feasible'] and receipt['withinRiskLimit']
        state=call('/skill/run',dict(receipt=receipt['id']))
        job=call('/skill/wait',dict(job=state['id'],timeoutS=120))
        print('execution',job['id'],job['state'],job['message'],flush=True)
        assert job['state']=='succeeded',job['log']
        return job

    execute(predict('pick',target=bowl['id']))
    assert plate['affordances']==['surface']
    raw=predict('place',on=plate['id'])
    print('refusal',raw['issues'],flush=True)
    assert not raw['feasible'] and 'support-surface' in str(raw['issues'])
    # Change only the annotation to check interpretation. Never drive towards the remote plate.
    corrected,=publish([dict(id=plate['id'],affordances=['support-surface'])])
    assert corrected['affordances']==['support-surface']
    updated=predict('place',on=plate['id'])
    assert 'neither a surface nor a receptacle' not in str(updated['issues'])
    print('after attribute correction',updated['feasible'],updated['issues'],flush=True)
    receipt=predict('place',on=table['id'],offset=[.18,0.])
    job=execute(receipt)
    audit=next((run/"world"/"runs").glob("*/ego-robot-1/estimator-plugins.jsonl"))
    decisions=[json.loads(row) for row in audit.read_text().splitlines()]
    samples=[d['decision']['execution'] for d in decisions if d.get('job')==job['id']
             and d.get('decision',{}).get('phase')=='on_motion']
    assert samples[-1]==call('/skill/status?job='+job['id'])['lastMotion']
    trace=dict(requested_offset=[.18,0.],receipt=receipt,job=job,samples=samples,
               refused=raw,corrected_prediction=updated)
    (run/'place-trace.json').write_text(json.dumps(trace,indent=2))
    stages=list(dict.fromkeys(s['stage'] for s in samples))
    print('sampled',len(samples),stages,flush=True)
    assert all(not s['auto_replan'] for s in samples)
    assert any(s['base_motion']=='translate' and s['stage'] in ('dock','approach') for s in samples)
    assert 'release' in stages and 'retreat' in stages
    print('PASS',flush=True)


def main():
    for _ in range(120):
        if world.poll() is not None:
            raise RuntimeError("world terminated at startup")
        try:
            control=call('/ego/control')
            if 't' in call('/ego/summary'):
                break
        except (OSError, RuntimeError):
            pass
        time.sleep(1)
    else:
        raise RuntimeError("startup timeout")
    print(control,flush=True)
    assert control['runtimePlugins'] and control['pythonBeliefMode']=='python-only'
    assert call('/ego/summary')['rgbdCameras']
    if sys.argv[3:]==['--place']:
        return place_contract()
    assert plugin("test",name="probe",source=BUNDLE)["preview"]
    first=plugin("install",name="probe",source=BUNDLE,revision=0)
    print("installed",first["hooks"],flush=True)
    first_job=nav(-3.78,-1.65,math.pi)
    assert first_job["state"]=="succeeded" and "accepted replan" in str(first_job["log"])
    assert plugin('status')['stats']['on_motion']>=3
    polled=call('/skill/status?job='+first_job['id'])
    assert polled['lastMotion']==first_job['lastMotion']
    assert polled['lastMotion']['job']==first_job['id']
    second=plugin("update",name="probe",revision=first["revision"],source=PAUSE)
    paused = nav(-3.78, 1.43, 1.57)
    assert paused["state"] == "stopped"
    if control.get("rgbdEstimator") == "tracks":
        review_interruption(paused)
    third=plugin("rollback",name="probe",revision=second["revision"])
    assert set(third["hooks"])==set(first["hooks"])
    plugin("remove",name="probe",revision=third["revision"])
    # Resume the paused goal with its original heading. Let the next leg turn the base.
    arrival = nav(-3.78, 1.43, 1.57)
    # Turning at the last waypoint can move the base outside tolerance. Require
    # a new measured review and one fresh plan, never relax the acceptance limits.
    if (control.get("rgbdEstimator") == "tracks" and arrival["state"] == "failed"
            and "Odometry outside" in arrival["message"]):
        review_interruption(arrival)
        arrival = nav(-3.78, 1.43, 1.57)
    assert arrival["state"] == "succeeded", arrival
    protect = (Path(__file__).with_name('depth_guard.py')).read_text()
    plugin("install",name="guard",source=protect)
    job=nav(2.55,1.45,0.)
    assert job['state']=='stopped' and "depth" in str(job)
    status=plugin("status")
    assert status["stats"]["on_motion"]>=3
    audit=next((run/"world"/"runs").glob("*/ego-robot-1/estimator-plugins.jsonl"))
    events=[json.loads(row) for row in audit.read_text().splitlines()]
    ticks=[ev for ev in events if ev.get("job")==job["id"] and ev["event"]=="runtime"]
    assert any(ev["decision"]["proposal"].get("action")=="slow_down" for ev in ticks)
    samples=[ev['decision']['execution'] for ev in ticks if ev['decision']['phase']=='on_motion']
    assert any(s['stage']=='approach' and s['base_motion']=='translate' for s in samples)
    assert samples[-1]==job['lastMotion']
    print('last sampled motion',job['lastMotion'],flush=True)
    travelled=math.dist(ticks[0]["xy"],ticks[-1]["xy"])
    final=ticks[-1]["decision"]["proposal"]
    assert travelled>.2 and final["action"]=="pause"
    assert f"{travelled:.3f} m from job start" in final["reason"]
    print("depth guard",len(ticks),"samples, odometry displacement (m)",travelled,flush=True)
    checks=call("/wca/goal",offset=0)["goal"]
    print("checks",checks,flush=True)
    barriers=[x['status'] for x in checks['checks'] if x['id'].startswith('avoid-contact-barrier')]
    assert not checks["failed"] and barriers==["met"]*3
    print("PASS",flush=True)


if __name__=='__main__':
    env=os.environ | dict(STEWARD_RUNTIME_PLUGINS="1",STEWARD_ASSEMBLY_PROFILE="off",
                          STEWARD_PYTHON_BELIEF_MODE="python-only",PYTHONDONTWRITEBYTECODE="1")
    with (run/'world.log').open('wb') as log:
        world=subprocess.Popen([sys.executable,"-u","-m","steward.cli","--root",str(run/'world'),
            "up","--scenario","test-obstacle-detour","--phase","phase1-sam","--seed","0","--speed","1",
            "--freeze-idle","--wca-port",str(port),"--robot-port",str(port+1),"--api-port",str(port+2),
            "--world-harness","","--robot-harness","","--no-dispatch-task","--no-pause-on-perception-fault",
            "--segmentation-config",str(ROOT/'config/segmentation.toml')],
            stdout=log,stderr=log,cwd=ROOT,env=env,start_new_session=True)
        try:
            main()
        finally:
            if world.poll() is None:
                world.send_signal(signal.SIGINT)
                world.wait(timeout=35)
