"""Deterministic shared logistic probe. Compare a short fit against the full fit."""
import json, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax
from scipy.stats import spearmanr
from features import extract
from data import train,N,SEEDS

def quality(scores,y):
    return dict(errors=int((scores.argmax(1)!=y).sum()), ce=float(-log_softmax(scores,1)[np.arange(len(y)),y].mean()))

def standard(z):
    mu = z[:N].mean(0,dtype='d').astype('f')
    s = (z[:N]-mu).std()
    return (z-mu)/s,mu,s

def fit(z,y,reg=10,iters=100):
    xx = np.ascontiguousarray(np.column_stack((z,np.ones(len(z),'f'))))
    x = xx[:N]
    def obj(p):
        w = p.astype('f').reshape(-1,10)
        r = x@w
        r -= r.max(1,keepdims=True)
        loss = -r[np.arange(N),y[:N]].sum(dtype='d')
        np.exp(r,out=r)
        s = r.sum(1)
        loss += np.log(s).sum(dtype='d')
        r /= s[:,None]
        r[np.arange(N),y[:N]] -= 1
        return loss+.5*reg*(p@p), (x.T@r+reg*w).ravel().astype('d')
    history = []
    def cb(p):
        history.append(quality(xx[N:]@p.astype('f').reshape(-1,10), y[N:]))
    res = minimize(obj,np.zeros(x.shape[1]*10),jac=True,method='L-BFGS-B',callback=cb,
                   options=dict(maxiter=iters,ftol=1e-8))
    return res.x.reshape(-1,10).astype('f'),history

def main():
    x,y = train()
    trials = [dict(kind=k) for k in ('side','ink','cavity','haar','ridge','diag','soft','unsigned')]
    trials.extend(dict(kind='random',seed=s) for s in SEEDS)
    trials.extend([dict(norm=0),dict(root=1),dict(norm=0,root=1),dict(norm=1024),dict(root=.35),
                   dict(h=5,w=5),dict(w=5),dict(h=5),dict(w=4),dict(w=5,t=2),dict(h=5,w=5,t=2),
                   dict(w=5,norm=1024),dict(w=5,root=.35),dict(w=5,t=4)])
    rows = []
    for i,spec in enumerate(trials):
        start = time.perf_counter()
        z,mu,s = standard(extract(x,**spec))
        cent = np.array([z[:N][y[:N]==j].mean(0) for j in range(10)])
        nearest = quality(z[N:]@cent.T-.5*(cent**2).sum(1),y[N:])['errors']
        w,hist = fit(z,y)
        row = dict(spec=spec,d=len(mu),centroid=nearest,short=hist[7],full=hist[-1],seconds=time.perf_counter()-start)
        print(i,row,flush=True)
        rows.append(row)
        with open('results/screen.json','w') as f: json.dump(rows,f,indent=2)
    print(spearmanr(*[[r[k]['errors'] for r in rows] for k in ('short','full')]))
if __name__=='__main__': main()
