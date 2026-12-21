"""Example sensor-only corridor check. No scenario coordinates or object names."""
def on_estimate(ctx):
    z=ctx['depth_mm'].astype(float)/1000
    v,u=np.indices(z.shape)
    K,T=ctx['K'],np.array(ctx['T_odom_camera'])
    p=np.stack(((u-K[0][2])*z/K[0][0],(v-K[1][2])*z/K[1][1],z),axis=-1)
    q=p@T[:3,:3].T+T[:3,3]
    ctx['state']['points']=q[(z>0)&(q[:,:,2]>.15)&(q[:,:,2]<1.05),:2]


def on_motion(ctx):
    if ctx['skill']!='navigate' or len(ctx['remaining_path'])<2:
        return
    start,end=np.array(ctx['remaining_path'][:2])
    memory=ctx['state']
    if memory.get('job')!=ctx['execution']['job']:
        memory.update(job=ctx['execution']['job'],origin=start)
        memory.pop('first_detection',None)
    vec=end-start
    length=np.linalg.norm(vec)
    if length<.35:
        return
    axis=vec/length
    delta=ctx['state']['points']-start
    along=delta@axis
    lateral=abs(delta@np.array([-axis[1],axis[0]]))
    # Ignore self in the near field and test only the next part of the route.
    hits=(along>.50)&(along<min(length,1.55))&(lateral<.26)
    if hits.sum()>=10:
        distance=float(np.percentile(along[hits], 5))
        first=memory.setdefault('first_detection',start)
        travel=float(np.linalg.norm(start-memory['origin']))
        since=float(np.linalg.norm(start-first))
        reason=(f'depth ahead, {hits.sum()} points in corridor, {distance:.3f} m ahead, '
                f'{travel:.3f} m from job start, {since:.3f} m since detection')
        if distance < 1.05:
            return {'action':'pause','reason':reason}
        return {'action':'slow_down','scale':.5,'reason':reason}
