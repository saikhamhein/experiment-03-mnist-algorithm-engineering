"""Investigate a separate, moment-based deskew hypothesis and grid placement."""
import time,json
import numpy as np
import pairs
from screen import standard,fit
from data import N,train
from features import extract

def deskew(x,alpha):
    q=np.arange(28,dtype='f')-13.5
    def block(x):
        a=x.astype('f')
        slope=((a@q)@q)/((a.sum(2)@(q*q))+1)
        u=np.arange(28,dtype='f')+alpha*slope[:,None,None]*q[None,:,None]
        j=np.floor(u).astype(int)
        def get(j):
            return np.take_along_axis(a,np.clip(j,0,27),axis=2)*((j>=0)&(j<28))
        return (get(j)*(1-(u-j))+get(j+1)*(u-j)).astype('f')
    return np.concatenate([block(x[i:i+1000]) for i in range(0,len(x),1000)])

if __name__=='__main__':
    x,y=train()
    configs=[(1.,{}),(.5,{}),(1.,dict(h=6,w=4)),(.5,dict(h=6,w=4))]
    configs+=[(0.,dict(h=6,w=4,**s)) for s in [dict(t=2),dict(t=4),dict(norm=1024),dict(norm=0),dict(root=.35)]]
    for alpha,spec in configs:
        start=time.perf_counter()
        u=deskew(x,alpha) if alpha else x
        z,_,_=standard(extract(u,**spec))
        _,hist=fit(z,y)
        row=dict(alpha=alpha,spec=spec,**hist[-1],seconds=time.perf_counter()-start)
        print(row,flush=True)
        with open('results/geometry.jsonl','a') as f: print(json.dumps(row),file=f)
    pairs.x=deskew(x,.5)
    pairs.y=y
    pairs.grow('shear',dict(h=6,w=4),[0,64,192,288])
