"""Exercise both stand-alone CLIs and the Python integer reference on non-test data."""
import subprocess,sys
from pathlib import Path
import numpy as np
from data import train,N
from features import quant_features
from native import FLAGS,REF

def reference(x):
    blob=Path('models/shrink_160_int.dat').read_bytes()
    bias=np.frombuffer(blob[:40],'<i4')
    w=np.frombuffer(blob[40:3208],'i1').reshape(9,352)
    l,r=np.frombuffer(blob[3208:3528],'u1').reshape(-1,2).T
    z=quant_features(x).astype('i8')
    score=bias[:9]+bias[9]*(z@w[:,:192].T)+(z[:,l]*z[:,r])@w[:,192:].T
    return np.column_stack((score,np.zeros(len(x),int))).argmax(1)

if __name__=='__main__':
    x,y=train()
    edge=np.zeros((4,28,28),np.uint8)
    edge[1]=255
    edge[2,:,::2]=255
    edge[3,::2]=255
    x=np.vstack([x[N:],edge,np.random.default_rng(91).integers(0,256,(1024,28,28),dtype='u1')])
    target=reference(x)
    print('Images',len(x),'validation errors',int((target[:5000]!=y[N:]).sum()))
    for mode,flags in [('ref',REF),('fast',FLAGS),('san','-std=c++17 -O1 -march=native -fsanitize=undefined,address -fno-sanitize-recover=all')]:
        if mode=='san' and '--san' not in sys.argv: continue
        exe='runs/digit-'+mode
        subprocess.run(['g++',*flags.split(),'digit.cpp','-o',exe],check=True)
        cmd=[exe,'models/shrink_160_int.dat']
        p=subprocess.run(cmd,input=x.tobytes(),capture_output=True)
        if p.stderr: print(p.stderr.decode())
        p.check_returncode()
        assert np.array_equal(np.fromstring(p.stdout.decode(),sep=' ',dtype=int),target)
        assert subprocess.run(cmd,input=b'x',capture_output=True).returncode==2
        print(mode,'passed')
