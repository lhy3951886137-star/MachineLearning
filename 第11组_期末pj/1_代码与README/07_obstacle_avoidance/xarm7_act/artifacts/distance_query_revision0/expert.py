"""Teacher-only joint-space RRT-Connect; simulation truth is never an actor input."""
import numpy as np


def segment_free(env,a,b,step=.025):
    n=max(1,int(np.ceil(np.max(np.abs(b-a))/step)))
    return all(env.free(a+(b-a)*(i/n)) for i in range(1,n+1))


def plan(env,seed,max_iterations=4000):
    rng=np.random.default_rng(seed);start=env.data.qpos[env.qadr].copy()
    goal=env.ik(env.goal,start)
    if goal is None or not env.free(goal):goal=np.array(env.layout['goal_q'])
    assert env.free(start) and env.free(goal)
    if segment_free(env,start,goal):path=[start,goal]
    else:
        trees=[([start],[-1]),([goal],[-1])];path=None
        def extend(tree,target):
            nodes,parents=tree;i=int(np.argmin([np.linalg.norm(q-target) for q in nodes]));d=target-nodes[i]
            nxt=nodes[i]+d*min(1.,.20/max(np.linalg.norm(d),1e-9))
            if not segment_free(env,nodes[i],nxt):return None,False
            nodes.append(nxt);parents.append(i);return len(nodes)-1,bool(np.linalg.norm(nxt-target)<1e-7)
        def branch(tree,i):
            out=[]
            while i>=0:out.append(tree[0][i]);i=tree[1][i]
            return out[::-1]
        for iteration in range(max_iterations):
            side=iteration%2;target=rng.uniform(env.lower,env.upper) if rng.random()>.2 else trees[1-side][0][0]
            index,_=extend(trees[side],target)
            if index is None:continue
            target=trees[side][0][index]
            for _ in range(100):
                other,reached=extend(trees[1-side],target)
                if other is None:break
                if reached:
                    left=branch(trees[side],index);right=branch(trees[1-side],other)
                    path=left+right[-2::-1] if side==0 else right+left[-2::-1];break
            if path is not None:break
        if path is None:raise RuntimeError('RRT-Connect budget exhausted')
    for _ in range(100):
        if len(path)<3:break
        i,j=sorted(rng.choice(len(path),2,replace=False))
        if j>i+1 and segment_free(env,path[i],path[j]):path=path[:i+1]+path[j:]
    dense=[]
    for a,b in zip(path[:-1],path[1:]):
        n=max(1,int(np.ceil(np.max(np.abs(b-a))/.015)))
        dense.extend(a+(b-a)*(i/n) for i in range(1,n+1))
    assert len(dense)<220,('Expert path exceeds episode budget',len(dense))
    return dense,dict(waypoints=len(path),command_steps=len(dense),planner='RRT-Connect; deterministic shortcuts; actual actuator execution required')
