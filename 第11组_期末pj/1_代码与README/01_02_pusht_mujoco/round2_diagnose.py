"""Replay the frozen first-round best, with paired execution ablations."""
import argparse,collections,json,time
from pathlib import Path
import torch
from round2_common import ROOT,R2,Policy,evaluate,save_json

def diagnose(full=True):
    torch.set_num_threads(4)
    out=R2/'diagnostics';out.mkdir(parents=True,exist_ok=True)
    variants=[('execute2',2,None),('execute1',1,None),('ensemble001',1,.01)] if full else [('execute2',2,None)]
    summary={}
    for name,steps,coeff in variants:
        existing=out/name/'summary.json'
        if existing.exists():result=json.loads(existing.read_text())
        else:
            policy=Policy(ROOT/'runs/state_act/best.pt',steps,coeff)
            result=evaluate(policy,list(range(900000,900020)),out/name,traces=True)
            del policy;torch.cuda.empty_cache()
        summary[name]={k:v for k,v in result.items() if k!='episodes'}
        summary[name]['failure_counts']=dict(collections.Counter(r['failure_type'] for r in result['episodes']))
        print(json.dumps(dict(variant=name,**summary[name])),flush=True)
        save_json(out/'comparison.json',summary)
    return summary

if __name__=='__main__':diagnose()
