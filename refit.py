"""Hold the 160 interaction sites fixed to isolate shear and penalty effects."""
from data import N,train
from tilt import warp
from features import extract
from screen import fit,standard
import numpy as np
import time,json

def refit(name,strength,p,gain=.5,reg=10):
    t=time.perf_counter()
    if strength<0:
        u=x.astype('f')
        u=(np.pad(u[:,:,:-1],((0,0),(0,0),(1,0)))+u)*.5
    else: u=warp(x,strength) if strength else x
    z,mu,s=standard(extract(u,h=6,w=4))
    sd=(.2+z[:N].std(0))**.5
    s=s*sd
    z/=sd
    l,r=p.T
    w,hist=fit(np.column_stack((z,gain*z[:,l]*z[:,r])),y,reg=reg)
    a=w[:len(mu)].astype('d')/s[:,None]
    v=w[len(mu):-1].astype('d')*gain/(s[l]*s[r])[:,None]
    bias=w[-1]-mu@a+(mu[l]*mu[r])@v
    np.add.at(a,l,-mu[r,None]*v)
    np.add.at(a,r,-mu[l,None]*v)
    np.savez('runs/'+name,w=np.vstack([a,v,bias]).astype('f'),p=p)
    row=dict(name=name,spec=dict(h=6,w=4),source='lean_160',strength=strength,reg=reg,gain=gain,
             **hist[-1],seconds=time.perf_counter()-t)
    print(row,flush=True)
    with open('results/pairs.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    x,y=train()
    p=np.load('runs/lean_160.npz')['p']
    for a in (-1,0,4,6,10,12,16):
        refit('slope'+str(a),a,p)
    for reg in [1,4,25,70]:
        refit('lambda'+str(reg),8,p,reg=reg)
