"""Slant estimate on a sparse grid, fixed 1/32-pixel linear interpolation."""
import numpy as np
from data import train
import pairs
import sparse

def warp(x,strength=8):
    q=np.arange(-23,22,4,dtype=np.int32)
    def block(x):
        sample=x[:,2:26:2,2:26:2].astype(np.int32)
        top=(sample@q)@q
        bottom=4+sample.sum(2,dtype=np.int32)@(q*q)
        # Half correction times 32, with doubled row coordinates.
        y=np.arange(-25,26,2,dtype='i8')
        den=bottom[:,None].astype('i8')
        dx=(2*strength*top[:,None]*y+den)//(2*den)
        dx=np.clip(dx,-8*abs(y),8*abs(y)).astype('i4')
        j=np.arange(28)+(dx[:,:,None]>>5)
        w=dx[:,:,None]&31
        def get(j):
            return np.take_along_axis(x[:,1:-1],np.clip(j,0,27),axis=2)*((j>=0)&(j<28))
        z=(get(j)*(32-w)+get(j+1)*w).astype('f')/32
        return np.pad(z,((0,0),(1,1),(0,0)))
    return np.concatenate([block(x[i:i+1024]) for i in range(0,len(x),1024)])

if __name__=='__main__':
    x,y=train()
    pairs.x=sparse.x=warp(x)
    pairs.y=sparse.y=y
    spec=dict(h=6,w=4)
    pairs.grow('tilt',spec,[0,48,112,160,256,448])
    sparse.grow('tilteach',spec,[48,96])
    pairs.grow('tilt66',dict(h=6,w=6),[0,96,224,448])
