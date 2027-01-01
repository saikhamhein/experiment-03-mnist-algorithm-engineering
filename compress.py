"""Backward pruning and refitting the over-budget model."""
import json,time
import numpy as np
import pairs
from screen import standard,fit
from data import train,N,SEEDS
from tilt import warp
from features import extract

def reduce(z,y,path,budgets,scale,gain):
    start=time.perf_counter()
    z,mu,s=standard(z)
    sd=(.2+z[:N].std(0))**scale
    s=s*sd
    z/=sd
    dic=np.load('runs/'+path+'.npz')
    p=dic['p']
    d=len(mu)
    c=dic['w'][d:-1]*s[p].prod(1)[:,None]
    for n in budgets:
        score=(c*c).sum(1)
        p=p[np.argsort(-score,kind='stable')[:n]]
        l,r=p.T
        design=np.column_stack((z,gain*z[:,l]*z[:,r]))
        w,hist=fit(design,y)
        a=w[:d].astype('d')/s[:,None]
        c=w[d:-1].astype('d')*gain
        v=c/(s[l]*s[r])[:,None]
        bias=w[-1]-mu@a+(mu[l]*mu[r])@v
        np.add.at(a,l,-mu[r,None]*v)
        np.add.at(a,r,-mu[l,None]*v)
        name='prune'+path.split('_')[0]+'_'+str(n)
        np.savez('runs/'+name,w=np.vstack([a,v,bias]).astype('f'),p=p)
        row=dict(name=name,spec=spec,source=path,scale=scale,gain=gain,**hist[-1],seconds=time.perf_counter()-start)
        print(row,flush=True)
        with open('results/pairs.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    x,y=train()
    spec=dict(h=6,w=4)
    pairs.x=warp(x)
    pairs.y=y
    pairs.grow('lean',spec,[0,64,112,160,224,448],scale=.5,gain=.5)
    reduce(extract(pairs.x,**spec),y,'tilt_448',[240,160,96],.5,.5)
    reduce(extract(x,**spec),y,'rect_640',[352,224,160,96],.5,.5)
    pairs.x=x
    for seed in SEEDS: pairs.grow('rand'+str(seed),spec,[224],gain=.5,scale=.5,random=seed)
