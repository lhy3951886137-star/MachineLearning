"""Read-only convex separation certificates for reset validation, not actor scoring.

MuJoCo3.3.7 mj_geomDistance can return exact zero for separated objects. A positive
support gap along any unit axis proves disjointness independently of that query.
Fallback axes are the complete convex-polyhedron SAT face/edge-cross axis set.
"""
import itertools
import numpy as np
from scipy.spatial import ConvexHull


def gap(a,b,axis):
    norm=np.linalg.norm(axis)
    if norm<1e-12:return None
    axis=np.asarray(axis,float)/norm;pa=a@axis;pb=b@axis
    value=max(float(pa.min()-pb.max()),float(pb.min()-pa.max()))
    return dict(lower_bound_m=value,axis=axis.tolist()) if value>1e-9 else None


def separate(a,b,axes=()):
    for axis in list(np.eye(3))+list(axes)+[a.mean(0)-b.mean(0)]:
        proof=gap(a,b,axis)
        if proof:return proof
    ha=ConvexHull(a);hb=ConvexHull(b)
    for axis in list(ha.equations[:,:3])+list(hb.equations[:,:3]):
        proof=gap(a,b,axis)
        if proof:return proof
    def edges(hull,vertices):
        index=set()
        for face in hull.simplices:
            for i,j in itertools.combinations(face,2):index.add(tuple(sorted((int(i),int(j)))))
        return [vertices[j]-vertices[i] for i,j in index]
    ea=edges(ha,a);eb=edges(hb,b)
    for u in ea:
        for v in eb:
            proof=gap(a,b,np.cross(u,v))
            if proof:return proof
    return None


def local_vertices(model,geom):
    kind=int(model.geom_type[geom])
    if kind==6:
        return np.array(list(itertools.product([-1.,1.],repeat=3)))*model.geom_size[geom]
    if kind==7:
        mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
        return np.asarray(model.mesh_vert[start:start+count],dtype=float)
    raise AssertionError(('Unsupported reset certificate geometry',kind,geom))


def certify_reset_obstacles(env,data):
    cache={};proofs=[]
    def vertices(g):
        if g not in cache:cache[g]=local_vertices(env.model,g)@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        return cache[g]
    for a in sorted(env.robot):
        for b in env.obstacle_ids:
            va,vb=vertices(a),vertices(b)
            proof=separate(va,vb,axes=data.geom_xmat[b].reshape(3,3).T)
            assert proof is not None,('Actual reset convex geoms intersect or touch',a,b)
            proofs.append(dict(robot_geom=a,obstacle_geom=b,**proof))
    return proofs


def audit_certificate():
    box=np.array(list(itertools.product([-1.,1.],repeat=3)))
    assert separate(box,box) is None
    assert separate(box,box+[.5,0,0]) is None
    assert separate(box,box+[2.,0,0]) is None
    p=separate(box,box+[2.1,0,0]);assert p and abs(p['lower_bound_m']-.1)<1e-9
    return dict(status='PASS',overlap_and_touch_rejected=True,separated_boxes_positive_certificate=True)
