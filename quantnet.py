"""Give the hybrid exactly the integer histogram samples too."""
import torch,json
from data import train,SEEDS
from nets import learn
if __name__=='__main__':
    torch.set_num_threads(2)
    x,y=train()
    spec=dict(h=6,w=4,quant=True)
    for size,lr,drop in [(64,.008,.2),(96,.005,.25)]:
        learn(x,y,'feat'+str(size),17,lr,drop,spec=spec)
    candidates=[json.loads(s) for s in open('results/nets.jsonl')]
    best=min((r for r in candidates if r['tag'].startswith('quant') and r['seed']==17),
             key=lambda r:(r['errors'],r['ce']))
    for seed in SEEDS[1:]:
        learn(x,y,best['name'],seed,best['lr'],best['drop'],spec=spec)
