"""The only path to official test data. A hash check is mandatory."""
import bz2,hashlib,json,os
from pathlib import Path
from urllib.request import urlopen
import cv2
import numpy as np
from scipy.stats import binomtest
from data import data
from native import Bench,index,CPU
from freeze import check,digest,LOCK

def external():
    fname=Path('runs/usps.t.bz2')
    if not fname.exists():
        url='https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2'
        raw=urlopen(url,timeout=60).read()
        assert hashlib.md5(raw).hexdigest()=='8ea070ee2aca1ac39742fdd1ef5ed118'
        fname.write_bytes(raw)
    assert hashlib.md5(fname.read_bytes()).hexdigest()=='8ea070ee2aca1ac39742fdd1ef5ed118'
    lines=bz2.decompress(fname.read_bytes()).decode().splitlines()
    x=np.zeros((len(lines),28,28),'u1')
    y=[]
    for i,line in enumerate(lines):
        k,*px=line.split()
        y.append(int(k)-1)
        a=np.array([v.split(':')[1] for v in px],'f').reshape(16,16)
        a=np.clip(np.rint(127.5*(a+1)),0,255).astype('u1')
        x[i,4:24,4:24]=cv2.resize(a,(20,20),interpolation=cv2.INTER_LINEAR)
    assert len(y)==2007 and min(y)==0 and max(y)==9
    return x,np.asarray(y)

def shifts(x):
    for dx in [-2,2]:
        a=np.zeros_like(x)
        if dx<0: a[:,:,:dx]=x[:,:,-dx:]
        else: a[:,:,dx:]=x[:,:,:-dx]
        yield 'shift'+str(dx),a
    for angle in [-10,10]:
        m=cv2.getRotationMatrix2D((13.5,13.5),angle,1)
        yield 'rotate'+str(angle),np.stack([cv2.warpAffine(i,m,(28,28),flags=cv2.INTER_LINEAR,borderValue=0) for i in x])
    cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for name,op in [('thick',cv2.dilate),('thin',cv2.erode)]:
        yield name,np.stack([op(i,cross,borderType=cv2.BORDER_CONSTANT,borderValue=0) for i in x])
    noise=np.random.default_rng(809).normal(0,20,x.shape)
    yield 'noise',np.rint(x+noise).clip(0,255).astype('u1')
    yield 'gain',np.rint(x*.6).astype('u1')
    a=x.copy()
    a[:,11:17,11:17]=0
    yield 'block',a

def paired(a,b):
    n=len(a)
    w=int((a&~b).sum())
    l=int((b&~a).sum())
    draws=np.random.default_rng(2027).multinomial(n,[w/n,l/n,1-(w+l)/n],size=100000)
    ci=np.percentile((draws[:,0]-draws[:,1])*(100/n),[2.5,97.5])
    return dict(wins=w,losses=l,delta=(w-l)*100/n,ci=ci.tolist(),
                p=binomtest(w,w+l).pvalue if w+l else 1.)

def timing(bench,x):
    rng=np.random.default_rng(188)
    times={r['id']:[] for r in bench.records}
    for r in bench.records: bench.classify(r,x[:1024])
    for _ in range(21):
        sample=x[rng.permutation(len(x))[:2048]]
        for i in rng.permutation(len(bench.records)):
            r=bench.records[i]
            bench.classify(r,sample[:64])
            times[r['id']].append(bench.classify(r,sample,measure=True)[1])
    return {k:dict(median=float(np.median(dt)),p95=float(np.percentile(dt,95)),
                   rounds=np.median(dt,axis=1).tolist()) for k,dt in times.items()}

def main():
    frozen=check()
    primary=frozen['primary']
    records=index()
    bench=Bench(records,both=True)
    cv2.setNumThreads(1)
    os.sched_setaffinity(0,{CPU})
    archive=data()
    assert digest(archive)=='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
    with np.load(archive) as f: x,y=f['x_test'],f['y_test']
    assert x.shape==(10000,28,28) and len(y)==10000
    out=timing(bench,x)
    active={}
    for r in records:
        key=r['id']
        pred=bench.classify(r,x)
        other=bench.classify(r,x,True)
        active[key]=pred==y
        mat=np.bincount(y.astype(int)*10+pred,minlength=100).reshape(10,10)
        out[key].update(errors=int((pred!=y).sum()),confusion=mat.tolist(),
                        vs_portable=int((pred!=other).sum()),shifts={})
        print(key,out[key]['errors'],out[key]['median'],out[key]['p95'],out[key]['vs_portable'],flush=True)
    for key,hit in active.items():
        out[key]['primary_minus_model']=paired(active[primary],hit)
        if key.endswith('_int'): out[key]['integer_minus_float']=paired(hit,active[key[:-4]])
    for name,shift in shifts(x):
        for r in records:
            out[r['id']]['shifts'][name]=int((bench.classify(r,shift)!=y).sum())
    result=dict(freeze=digest(LOCK),primary=primary,models=out)
    target=Path('results/test.json')
    target.write_text(json.dumps(result,indent=2)+'\n')
    us,labels=external()
    for r in records:
        out[r['id']]['shifts']['usps']=int((bench.classify(r,us)!=labels).sum())
    target.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
