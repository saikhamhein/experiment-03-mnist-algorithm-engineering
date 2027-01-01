"""Development representations. No fitted image transforms."""
import numpy as np

def compass(u, v):
    a,b,c,d = [np.maximum(x,0) for x in (u,v,-u,-v)]
    ab,bc,cd,da = map(lambda p: np.minimum(*p), [(a,b),(b,c),(c,d),(d,a)])
    return np.stack([a-ab-da, ab, b-ab-bc, bc, c-bc-cd, cd, d-cd-da, da],-1)

def sides(x):
    s = x[:,1:27,1:27]
    e = s[:,1:25:2]+s[:,2:26:2]
    f = s[:,:,1:25:2]+s[:,:,2:26:2]
    return e[:,:,3::2]-e[:,:,:24:2], f[:,3::2]-f[:,:24:2]

def pool(z, h, w, t):
    def window(n):
        k = np.zeros((n,14),np.float32)
        for i in range(n):
            j = 6-n+2*i
            k[i,j:j+4] = [1,t,t,1]
        return k[:,1:-1].copy()
    channels = z.shape[-1]
    a = window(h) @ z.reshape(-1,12,12*channels)
    return (window(w) @ a.reshape(-1,12,channels)).reshape(-1,h,w,channels)

def extract(x, kind='side', h=6,w=6,t=3,norm=4096,root=.5,seed=17):
    def batch(x):
        x = x.astype('f')
        if kind=='ink':
            return x.reshape(-1,14,2,14,2).sum((2,4)).reshape(len(x),-1)
        if kind=='cavity':
            # Four rays to the nearest obstruction in grayscale morphology.
            z = x.reshape(-1,14,2,14,2).sum((2,4))
            rays = [np.maximum.accumulate(z, axis=k) for k in (1,2)]
            rays += [np.flip(np.maximum.accumulate(np.flip(z,k),k),k) for k in (1,2)]
            gap = np.stack([np.minimum(rays[i],rays[(i+1)%4])-z for i in range(4)],-1)
            return gap[:,1:-1,1:-1].reshape(len(x),6,2,6,2,4).sum((2,4)).reshape(len(x),-1)
        if kind=='haar':
            a,b,c,d = [x[:,i:i+24:2,j:j+24:2] for i in (1,4) for j in (1,4)]
            z = np.stack([abs((a-b)+(c-d)), abs((a+b)-(c+d)),
                          abs((a-b)-(c-d)), (a+b)+(c+d)],-1)
        elif kind=='ridge':
            z = x.reshape(-1,14,2,14,2).sum((2,4))
            lines = [2*z[:,1:13,1:13]-z[:,i:12+i,j:12+j]-z[:,2-i:14-i,2-j:14-j]
                     for i,j in ((0,1),(0,0),(1,0),(0,2))]
            z = np.maximum(np.stack(lines+[-l for l in lines],-1),0)
        elif kind=='random':
            rng = np.random.default_rng(seed)
            s = [x[:,i:i+24:2,j:j+24:2] for i in range(1,5) for j in range(1,5)]
            a,b,c,d,e,f,g,k = [s[i] for i in rng.choice(16,8,replace=False)]
            z = compass(a+b-c-d,e+f-g-k)
        else:
            u,v = sides(x)
            if kind=='diag':
                a,b = x[:,4::2,4::2]-x[:,1:25:2,1:25:2], x[:,4::2,1:25:2]-x[:,1:25:2,4::2]
                u,v = a-b,a+b
            if kind=='soft':
                z = np.maximum(np.stack([u,u+v,v,v-u,-u,-u-v,-v,u-v],-1),0)
            elif kind=='unsigned':
                z = compass(u,v)
                z = z[...,:4]+z[...,4:]
            else:
                z = compass(u,v)
        z = pool(z,h,w,t)
        if norm:
            z /= norm+z.sum(-1,keepdims=True)
        if root != 1:
            z **= root
        return z.reshape(len(x),-1)
    return np.concatenate([batch(x[i:i+1024]) for i in range(0,len(x),1024)])

def quant_features(x):
    """Exactly the unsigned feature samples consumed by the integer polynomial."""
    raw=extract(x,h=6,w=4,norm=0,root=1).astype('i8').reshape(len(x),-1,8)
    norm=(1<<30)//(raw.sum(-1,keepdims=True)+4096)
    table=np.rint(np.sqrt(np.arange(2048)/2048)*127).astype('u1')
    return table[((raw*norm+(1<<18))>>19)].reshape(len(x),-1).astype('f')
