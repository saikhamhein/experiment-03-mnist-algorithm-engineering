"""One separate paired augmentation experiment. Common five-view training set."""
import time,json
import cv2
import torch
import numpy as np
from data import train,N
from features import extract
from nets import learn
import screen

def views(x):
    rng=np.random.default_rng(73)
    samples=[x[:N]]
    for _ in range(4):
        a=np.empty_like(x[:N])
        for j,(deg,size,dx,dy) in enumerate(rng.uniform([-10,.92,-1,-1],[10,1.08,1,1],(N,4))):
            m=cv2.getRotationMatrix2D((13.5,13.5),deg,size)
            m[:,2]+=[dx,dy]
            a[j]=cv2.warpAffine(x[j],m,(28,28))
        samples.append(a)
    return samples

def math_fit(samples,x,y):
    t=time.perf_counter()
    spec=dict(h=6,w=4)
    z=np.concatenate([extract(a,**spec) for a in samples+[x[N:]]])
    screen.N=len(samples)*N
    z,mu,s=screen.standard(z)
    sd=(.2+z[:screen.N].std(0))**.5
    z/=sd
    s=s*sd
    p=np.load('runs/shrink_224.npz')['p']
    l,r=p.T
    design=np.column_stack((z,.5*z[:,l]*z[:,r]))
    labels=np.concatenate([np.tile(y[:N],len(samples)),y[N:]])
    w,hist=screen.fit(design,labels,reg=10)
    a=w[:len(mu)].astype('d')/s[:,None]
    v=w[len(mu):-1].astype('d')*.5/(s[l]*s[r])[:,None]
    bias=w[-1]-mu@a+(mu[l]*mu[r])@v
    np.add.at(a,l,-mu[r,None]*v)
    np.add.at(a,r,-mu[l,None]*v)
    np.savez('runs/aug_224',w=np.vstack([a,v,bias]).astype('f'),p=p)
    row=dict(name='aug_224',spec=spec,source='shrink_224',**hist[-1],seconds=time.perf_counter()-t)
    print(row,flush=True)
    with open('results/pairs.jsonl','a') as f: print(json.dumps(row),file=f)
    screen.N=N

if __name__=='__main__':
    torch.set_num_threads(2)
    x,y=train()
    samples=views(x)
    math_fit(samples,x,y)
    for name,lr,p in [('tiny12',.012,0.),('stride16',.012,.35)]:
        learn(x,y,name,17,lr,p,epochs=25,aug=lambda epoch:samples[(epoch-1)%5])
