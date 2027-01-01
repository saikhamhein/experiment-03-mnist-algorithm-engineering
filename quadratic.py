"""Discriminative low-rank class covariance, with optional coefficient pruning."""
import time,sys,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import N,train,SEEDS
from features import extract
from screen import standard,quality

def solve(z,y,rank=2,seed=17,reg=.1,epochs=32,keep=0,aug=None):
    # Score = prior + linear evidence + per-class energy along variation axes.
    # Work in units of RMS feature deviation times sqrt(D).
    torch.manual_seed(seed)
    data,mu,s = standard(z)
    d = len(mu)
    s = float(s)*np.sqrt(d)
    x = torch.from_numpy(data/np.float32(np.sqrt(d)))
    labels = torch.from_numpy(y)
    a = torch.zeros(d,10,requires_grad=True)
    v = (torch.randn(d,10*rank)*.3).requires_grad_()
    b = torch.zeros(10,requires_grad=True)
    opt = torch.optim.Adam([a,v,b],lr=.065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.003)
    def score(x):
        return x@a+b+(x@v).square().reshape(len(x),10,rank).sum(-1)
    mask = torch.ones_like(v)
    best = (1e6,1e6)
    hist = []
    for epoch in range(1,epochs+1):
        if keep and epoch<=epochs*.72:
            p = max(0,1-epoch/(epochs*.7))**3
            n = keep+round((d-keep)*p)
            with torch.no_grad():
                mask.zero_().scatter_(0,v.abs().topk(n,0).indices,1)
                v.mul_(mask)
        samples = x if aug is None else torch.from_numpy(((aug(epoch)-mu)/np.float32(s)))
        for i in torch.randperm(N).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(score(samples[i]),labels[i],reduction='sum')
            loss = loss+reg*len(i)/N*(v.square().sum()+a.square().sum())
            loss.backward()
            opt.step()
            if keep:
                with torch.no_grad(): v.mul_(mask)
        schedule.step()
        with torch.no_grad():
            q = quality(score(x[N:]).numpy(),y[N:])
            hist.append(q['errors'])
            if (not keep or epoch>=epochs*.7) and (q['errors'],q['ce']) < best:
                best = (q['errors'],q['ce'])
                export = dict(a=a.numpy().copy()/np.float32(s),v=v.numpy().copy()/np.float32(s),
                              b=b.numpy().copy(),mu=mu)
    return export,dict(history=hist,errors=best[0],ce=best[1])

def run(name,spec,**kwargs):
    start = time.perf_counter()
    z = extract(x,**spec)
    a,q = solve(z,y,**kwargs)
    row = dict(name=name,spec=spec,**kwargs,**q,seconds=time.perf_counter()-start)
    print(row,flush=True)
    np.savez('runs/'+name,**a)
    with open('results/quadratic.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    torch.set_num_threads(1)
    x,y=train()
    if sys.argv[1]=='pilot':
        for h,w in [(6,6),(6,5),(5,5)]:
            for r in (1,3,8):
                run(f'q{h}{w}r{r}',dict(h=h,w=w),rank=r)
        for r in (1,2,4,8):
            run(f'pr{r}',dict(w=5),rank=r,keep=144//r)
        for reg in (.01,.5,2):
            run(f'reg{reg}',dict(w=5),rank=4,keep=36,reg=reg)
