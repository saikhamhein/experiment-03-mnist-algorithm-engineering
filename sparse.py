"""Allocate a separate product budget to each discriminant. Fit all scores jointly."""
import time,json,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from data import N,train
from features import extract
from screen import standard,quality,fit

def solve(x,y,p,w,reg,gain):
    # Class-major batch of products. Joint likelihood couples its 10 regressions.
    d=x.shape[1]
    xx=np.ascontiguousarray(x.T)
    left,right=p.transpose(2,0,1)
    prod=(xx[left]*xx[right])*np.float32(gain)
    prod=np.ascontiguousarray(prod.transpose(0,2,1))
    def evaluate(w):
        return x@w[:d]+w[d]+(prod@w[d+1:].T[:,:,None])[:,:,0].T
    def obj(packed):
        w=packed.reshape(-1,10).astype('f')
        r=evaluate(w)[:N]
        r-=r.max(1,keepdims=True)
        loss=-r[np.arange(N),y[:N]].sum(dtype='d')
        np.exp(r,out=r)
        s=r.sum(1)
        loss+=np.log(s).sum(dtype='d')
        r/=s[:,None]
        r[np.arange(N),y[:N]]-=1
        dw=np.vstack([x[:N].T@r,r.sum(0),(r.T[:,None,:]@prod[:,:N])[:,0,:].T])
        return loss+.5*reg*(packed@packed),(dw+reg*w).ravel().astype('d')
    out=minimize(obj,w.astype('d').ravel(),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=70,ftol=1e-7))
    w=out.x.reshape(-1,10).astype('f')
    return w,evaluate(w)

def grow(name,spec,budgets,reg=10,gain=1.,scale=0.,penalty=0.):
    start=time.perf_counter()
    z,mu,s=standard(extract(x,**spec))
    scalevec=(.2+z[:N].std(0))**scale
    z/=scalevec
    s=s*scalevec
    d=z.shape[1]
    i,j=np.triu_indices(d)
    p=np.empty((10,0,2),int)
    used=np.zeros((10,len(i)),bool)
    w,_=fit(z,y,reg)
    scores=z@w[:-1]+w[-1]
    for count in budgets:
        resid=softmax(scores[:N],axis=1)
        resid[np.arange(N),y[:N]]-=1
        g=np.stack([(z[:N].T@(z[:N]*r[:,None]))[i,j] for r in resid.T])
        imp=abs(g)
        if penalty:
            z2=z[:N]**2
            curv=np.stack([(z2.T@(z2*(abs(r)*(1-abs(r)))[:,None]))[i,j] for r in resid.T])
            imp/=(reg+curv)**penalty
        imp[used]=-np.inf
        idx=np.argsort(-imp,axis=1,kind='stable')[:,:count-p.shape[1]]
        np.put_along_axis(used,idx,True,axis=1)
        p=np.concatenate((p,np.stack([i[idx],j[idx]],2)),axis=1)
        w,scores=solve(z,y,p,np.pad(w,((0,idx.shape[1]),(0,0))),reg,gain)
        a=w[:d].astype('d')/s[:,None]
        bias=w[d]-mu@a
        c=w[d+1:].T.astype('d')*gain
        for k in range(10):
            l,r=p[k].T
            c[k]/=s[l]*s[r]
            bias[k]+=mu[l]@(mu[r]*c[k])
            np.add.at(a[:,k],l,-mu[r]*c[k])
            np.add.at(a[:,k],r,-mu[l]*c[k])
        tag=name+'_'+str(count)
        np.savez('runs/'+tag,a=a.astype('f'),c=c.astype('f'),p=p,b=bias.astype('f'))
        row=dict(name=tag,spec=spec,reg=reg,gain=gain,scale=scale,penalty=penalty,
                 **quality(scores[N:],y[N:]),seconds=time.perf_counter()-start)
        print(row,flush=True)
        with open('results/sparse.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    x,y=train()
    if sys.argv[1]=='pilot':
        grow('alloc',dict(h=5,w=5),[32,64,128,224])
        grow('full',dict(h=6,w=6),[48,96,160])
        grow('std',dict(h=5,w=5),[48,128],scale=1.)
        grow('adj',dict(h=5,w=5),[48,128],penalty=.5)
