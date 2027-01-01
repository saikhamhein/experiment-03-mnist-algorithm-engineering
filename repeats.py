"""Repeat the selected settings without searching over seeds."""
import sys,json
import torch
from data import N,SEEDS,train
from nets import learn
if __name__=='__main__':
    x,y=train()
    torch.set_num_threads(int(sys.argv[1]))
    for name in sys.argv[2:]:
        trials=[json.loads(s) for s in open('results/nets.jsonl')]
        row=min((r for r in trials if r['name']==name and r['seed']==17 and not r['tag'].startswith('aug')),
                key=lambda r:(r['errors'],r['ce']))
        for seed in SEEDS[1:]:
            learn(x,y,name,seed,row['lr'],row['drop'],spec=row['spec'])
