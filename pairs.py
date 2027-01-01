"""Forward selection in two polynomial dictionaries. Use fit residuals only."""
import time, sys,json
import numpy as np
from scipy.special import softmax
from data import N,train
from screen import fit,standard,quality
from features import extract

def grow(name,spec,budgets,reg=10,gain=1.,random=None,scale=0.):
    start=time.perf_counter()
    z,mu,s=standard(extract(x,**spec))
    if scale:
        sd=(.2+z[:N].std(0))**scale
        z/=sd
        s=s*sd
    i,j=np.triu_indices(len(mu))
    pairs=np.empty((0,2),int)
    used=np.zeros(len(i),bool)
    rng=np.random.default_rng(random)
    for b in budgets:
        if b:
            if random is None:
                g=np.array([z[:N].T@(z[:N]*r[:,None]) for r in resid.T])
                importance=(g[:,i,j]**2).sum(0)
            else:
                importance=rng.random(len(i))
            importance[used]=-np.inf
            ids=np.argsort(-importance,kind='stable')[:b-len(pairs)]
            used[ids]=True
            pairs=np.vstack([pairs,np.stack([i[ids],j[ids]],1)])
        design=np.column_stack((z,gain*z[:,pairs[:,0]]*z[:,pairs[:,1]]))
        w,hist=fit(design,y,reg)
        resid=softmax(design[:N]@w[:-1]+w[-1],axis=1)
        resid[np.arange(N),y[:N]]-=1
        tag=name+'_'+str(b)
        a=w[:len(mu)].astype('d')/np.broadcast_to(s,mu.shape)[:,None]
        c=w[len(mu):-1].astype('d')*gain/np.broadcast_to(s,mu.shape)[pairs].prod(1)[:,None]
        bias=w[-1]-mu@a
        l,r=pairs.T
        bias+=(mu[l]*mu[r])@c
        np.add.at(a,l,-mu[r,None]*c)
        np.add.at(a,r,-mu[l,None]*c)
        out=np.vstack((a,c,bias)).astype('f')
        np.savez('runs/'+tag,w=out,p=pairs)
        row=dict(name=tag,spec=spec,reg=reg,gain=gain,random=random,scale=scale,**hist[-1],
                 seconds=time.perf_counter()-start)
        print(row,flush=True)
        with open('results/pairs.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    x,y=train()
    if sys.argv[1]=='pilot':
        for k,spec in [('sq',dict(h=5,w=5)),('rect',dict(h=6,w=4))]:
            grow(k,spec,[0,64,128,192,224,384,640])
        for reg,gain in [(40,1),(10,.4),(10,2)]:
            grow(f'g{gain}r{reg}',dict(h=5,w=5),[0,96,224,384],reg,gain)
