"""Execute an explicitly selected local Python helper in the isolated remote workspace."""
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    source=Path(sys.argv[1]).read_text(encoding='utf-8')
    result=subprocess.run(['ssh','-T','-o','ConnectTimeout=15','catlab',
        'cd /home/catlab/maniskill_pusht_obstacles_20261116 && .venv/bin/python -'],
        input=source,text=True,encoding='utf-8')
    raise SystemExit(result.returncode)
