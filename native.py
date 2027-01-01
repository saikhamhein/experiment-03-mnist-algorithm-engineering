"""Compile each graph as an independent unit and measure it out of line."""
import ctypes as ct
import json,os,subprocess,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

FLAGS='-std=c++17 -O3 -ffast-math -march=native -mprefer-vector-width=256 -mno-red-zone -fno-strict-aliasing -fPIC'
REF='-std=c++17 -O2 -ffp-contract=off -fno-tree-vectorize -mno-red-zone -fno-strict-aliasing -DPORTABLE -fPIC'
RUN=Path('runs')
CPU=6

def build(item):
    kernel,portable=item
    key=hashlib.sha256(kernel.encode()).hexdigest()[:10]+('ref' if portable else '')
    base=RUN/key
    source=f'#include "neural.hpp"\nextern "C" int predict(const Byte* x,const void* blob){{return {kernel}(x,blob);}}\n'
    obj=base.with_suffix('.o')
    so=base.with_suffix('.so')
    flags=(REF if portable else FLAGS)
    sig=hashlib.sha256((flags+source).encode()+b''.join(x.read_bytes() for x in sorted(Path('.').glob('*.hpp')))).hexdigest()
    if not so.exists() or not base.exists() or base.read_text()!=sig:
        subprocess.run(['g++',*flags.split(),'-fstack-usage','-x','c++','-c','-','-o',obj],input=source,text=True,check=True)
        subprocess.run(['g++','-shared',obj,'-o',so],check=True)
        base.write_text(sig)
    sizes=subprocess.check_output(['size','-A',obj],text=True)
    text=sum(int(s.split()[1]) for s in sizes.splitlines() if s.startswith('.text'))
    const=sum(int(s.split()[1]) for s in sizes.splitlines() if s.startswith('.rodata'))
    stack=base.with_suffix('.su').read_text().strip().splitlines()
    usage=[int(s.split('\t')[1]) for s in stack]
    # Sum if compiler outlined a helper. For one inlined function this is its frame.
    return (kernel,portable),(ct.CDLL(str(so)).predict,dict(code=text,constants=const,stack=sum(usage),frames=len(stack)))

class Bench:
    def __init__(self,records,both=False):
        self.records=records
        self.data={r['id']:Path('models',r['id']+'.dat').read_bytes() for r in records}
        subprocess.run(['g++',*FLAGS.split(),'-shared','timing.cpp','-o','runs/timing.so'],check=True)
        self.run=ct.CDLL('runs/timing.so').run
        self.run.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
        self.run.restype=None
        jobs=sorted({(r['kernel'],flag) for r in records for flag in ([False,True] if both else [False])})
        with ThreadPoolExecutor(5) as ex: self.libs=dict(ex.map(build,jobs))
    def classify(self,r,x,portable=False,measure=False):
        assert x.dtype==np.uint8 and x.flags.c_contiguous and x.shape[1:]==(28,28)
        y=np.empty(len(x),np.uint8)
        dt=np.empty(len(x),'u4') if measure else None
        fn=self.libs[r['kernel'],portable][0]
        self.run(fn,len(x),x.ctypes.data,self.data[r['id']],y.ctypes.data,dt.ctypes.data if measure else None)
        return (y,dt) if measure else y

def index():
    return json.loads(Path('models/index.json').read_text())

def validate(which):
    from data import train,N
    records=index()
    bench=Bench(records,both=True)
    x,y=[v[N:] for v in train()]
    report={}
    for r in records:
        name=r['id']
        ref=np.load('runs/'+name+'.val.npy')
        speedy=bench.classify(r,x)
        plain=bench.classify(r,x,True)
        row=dict(val_errors=int((speedy!=y).sum()),vs_fit=int((speedy!=ref).sum()),
                 portable_vs_fit=int((plain!=ref).sum()),**bench.libs[r['kernel'],False][1])
        report[name]=row
        print(name,row,flush=True)
    assert not any(r['vs_fit'] or r['portable_vs_fit'] for r in report.values())
    os.sched_setaffinity(0,{CPU})
    rng=np.random.default_rng(1701)
    for r in records:
        for mode in [False,True]:
            bench.classify(r,x[:1024],mode)
    times={(r['id'],mode):[] for r in records for mode in [False,True]}
    for i in range(11):
        sample=x[rng.permutation(len(x))[:2048]]
        order=[(r,m) for r in records for m in [False,True]]
        rng.shuffle(order)
        for r,m in order:
            bench.classify(r,sample[:64],m)
            _,dt=bench.classify(r,sample,m,True)
            times[r['id'],m].append(dt)
    for name,r in report.items():
        for mode,prefix in [(False,''),(True,'ref_')]:
            a=np.concatenate(times[name,mode])
            r[prefix+'median']=float(np.median(a))
            r[prefix+'p95']=float(np.percentile(a,95))
            r[prefix+'rounds']=[float(np.median(b)) for b in times[name,mode]]
        print(name,r['median'],r['p95'],r['ref_median'])
    Path('results/'+which+'.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__': validate(sys.argv[1] if len(sys.argv)>1 else 'validation')
