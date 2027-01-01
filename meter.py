"""Run one development stage and keep measured resource use including children."""
import json,resource,subprocess,sys,time
from pathlib import Path
stage,*cmd = sys.argv[1:]
Path('runs').mkdir(exist_ok=True)
start=time.time()
rc=subprocess.call(cmd)
r=resource.getrusage(resource.RUSAGE_CHILDREN)
row=dict(stage=stage,cmd=cmd,exit=rc,start=start,elapsed=time.time()-start,cpu=r.ru_utime+r.ru_stime,maxrss_kb=r.ru_maxrss)
with open('results/compute.jsonl','a') as f: print(json.dumps(row),file=f)
print(row)
sys.exit(rc)
