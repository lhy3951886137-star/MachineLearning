"""Run fresh training, freeze the selected EMA model, then evaluate 100 obstacle scenes."""
from pathlib import Path
import datetime
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    for name,args in [('train',['train_rnrdp.py']),('final_test',['evaluate_rnrdp.py','--checkpoint',str(ROOT/'models/rnrdp_best.pt')])]:
        with (ROOT/f'logs/{name}.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/args[0]),*args[1:]],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    (ROOT/'pipeline_complete.json').write_text(json.dumps({'status':'complete','training':True,'obstacle_episodes':100,
        'finished_beijing':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()},indent=2))


if __name__=='__main__':
    try:main()
    except Exception as error:
        (ROOT/'pipeline_failed.json').write_text(json.dumps({'error':str(error)}));raise
