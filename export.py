"""Export contiguous files in the same order that the standalone kernels consume."""
import json,sys
from pathlib import Path
import numpy as np
from data import train,OLD,N,SEEDS
from budget import budget
from features import extract,quant_features
from tilt import warp

def rows(name):
    return [json.loads(line) for line in Path('results/'+name+'.jsonl').read_text().splitlines()]

def fp(*arrays):
    return b''.join(np.asarray(a,'<f4').tobytes() for a in arrays)

def pack_int(w,p,d):
    u=(w[:,:9]-w[:,9:]).astype('d')
    # Feature units are 1/127. Separate steps for linear and squared terms.
    a,b,bias=u[:d]/127,u[d:-1]/127**2,u[-1]
    step=max(abs(b).max(initial=0)/127,abs(a).max()/127/256)
    mult=int(np.ceil(abs(a).max()/127/step))
    q=np.rint(np.vstack([a/mult,b])/step)
    assert abs(q).max()<=127
    bias=np.rint(bias/step)
    bound=abs(bias)+abs(q[:d]).sum(0)*127*mult+abs(q[d:]).sum(0)*127**2
    assert bound.max()<2**31
    table=np.rint(np.sqrt(np.arange(2048)/2048)*127).astype('u1')
    return (np.r_[bias,mult].astype('<i4').tobytes()+q.T.astype('i1').tobytes()+
            p.astype('u1').tobytes()+table.tobytes()),int(bound.max())

def emit(r,blob,ref):
    r.update(bytes=len(blob),ops=budget(r),val_errors=int((ref!=labels).sum()))
    (Path('models')/(r['id']+'.dat')).write_bytes(blob)
    np.save('runs/'+r['id']+'.val',ref)
    print(r['id'],r['val_errors'],r['ops']['total'],len(blob),flush=True)
    records.append(r)

def math_model(name,integer=False,classes=9):
    old=name in ('previous','linear')
    if old:
        k='expression' if name=='previous' else 'linear'
        item=json.loads((OLD/'results'/f'{k}.json').read_text())
        p=np.array(item['pairs'],int).reshape(-1,2)
        w=np.vstack([item['weights'],item['bias']]).astype('f')
        time=json.loads((OLD/'results/lock.json').read_text())['models'][k]['seconds']
        h=width=6
        classes=10
        separate=False
    else:
        info=next(t for t in rows('pairs')+rows('sparse') if t['name']==name)
        h,width=info['spec']['h'],info['spec']['w']
        time=info['seconds']
        if 'source' in info:
            time+=next(t['seconds'] for t in rows('pairs') if t['name']==info['source'])
        a=np.load('runs/'+name+'.npz')
        p=a['p']
        separate=p.ndim==3
        if not separate: w=a['w']
    tilt=8 if name.startswith(('tilt','prunetilt','lean','warp')) else int(name[5:]) if name.startswith('slope') else 0
    z=extract(warp(images,tilt) if tilt else images,h=h,w=width)
    d=z.shape[1]
    n=p.shape[-2]
    par=10*(d+n+1)
    ident=name+('_int' if integer else ('_ten' if classes==10 and not old else ''))
    r=dict(id=ident,kind='shared',h=h,w=width,tilt=tilt,p=n,train=par,classes=classes,
           track='prior' if old else ('aug' if name.startswith('aug') else 'math'),seconds=time)
    if separate:
        r.update(kind='separate',classes=10,kernel=f'separate<{h},{width},{n},{int(tilt)}>')
        blob=fp(a['a'].T,a['b'],a['c'])+p.astype('u1').tobytes()
        scores=z@a['a']+a['b']
        for j,(u,v) in enumerate(p.transpose(0,2,1)):
            scores[:,j]+=(z[:,u]*z[:,v])@a['c'][j]
    else:
        l,v=p.T
        scores=np.column_stack((z,z[:,l]*z[:,v]))@w[:-1]+w[-1]
        if integer:
            blob,bound=pack_int(w,p,d)
            r.update(kind='integer',bound=bound,kernel=f'integer_digit<{h},{width},{n}>')
            r['float_val_errors']=int((scores.argmax(1)!=labels).sum())
            raw=extract(images,h=h,w=width,norm=0,root=1).astype('i8').reshape(len(z),-1,8)
            norm=(1<<30)//(raw.sum(-1,keepdims=True)+4096)
            lookup=np.frombuffer(blob[-2048:],'u1')
            u=lookup[((raw*norm+(1<<18))>>19)].reshape(len(z),-1).astype('i8')
            t=np.frombuffer(blob[:40],'<i4')
            q=np.frombuffer(blob[40:40+9*(d+n)],'i1').reshape(9,d+n)
            out=t[:9]+(u@q[:,:d].T)*t[9]+(u[:,l]*u[:,v])@q[:,d:].T
            scores=np.column_stack([out,np.zeros(len(u),int)])
        else:
            r['kernel']=f'shared<{h},{width},{n},{int(tilt)},{classes}>'
            if classes==9: w=w[:,:9]-w[:,9:]
            blob=fp(w[:-1].T,w[-1])+p.astype('u1' if d<=256 else '<u2').tobytes()
    ref=scores.argmax(1)
    if not old and not integer:
        assert (ref!=labels).sum()==info['errors'],(name,(ref!=labels).sum(),info)
    emit(r,blob,ref)

def neural(row):
    import torch
    from torch import nn
    from nets import build
    name,tag,spec=row['name'],row['tag'],row['spec']
    data=np.load('runs/'+tag+'.npz')
    h,width=(spec['h'],spec['w']) if spec else (0,0)
    net=build(name,h*width*8,row['drop']).eval()
    net.load_state_dict({k:torch.from_numpy(data[k]) for k in net.state_dict()})
    quant=tag.startswith('quant')
    x=((quant_features(images) if quant else extract(images,**spec))-data['mu'])/data['std'] if spec else images[:,None].astype('f')/255
    with torch.inference_mode():
        ref=torch.cat([net(b) for b in torch.from_numpy(x).split(512)]).argmax(1).numpy()
    assert (ref!=labels).sum()==row['errors']
    packed=[]
    ch=0
    for i,layer in enumerate(net):
        if not isinstance(layer,(nn.Linear,nn.Conv2d)): continue
        w,b=layer.weight.detach().numpy(),layer.bias.detach().numpy()
        if i+1<len(net) and isinstance(net[i+1],(nn.BatchNorm2d,nn.BatchNorm1d)):
            bn=net[i+1]
            f=bn.weight.detach().numpy()/np.sqrt(bn.running_var.numpy()+bn.eps)
            b=bn.bias.detach().numpy()+(b-bn.running_mean.numpy())*f
            w=w*f.reshape(-1,*([1]*(w.ndim-1)))
        if not packed:
            if spec:
                w=w/data['std']
                b=b-w@data['mu']
            else: w=w/(1020 if name.startswith(('tiny','pool')) else 255)
        if w.ndim==4:
            ch=w.shape[0]
            w=w.transpose(2,3,1,0)
        elif ch:
            w=w.reshape(len(b),ch,-1).transpose(0,2,1)
            ch=0
        packed.extend([w,b])
    if name=='cnn': kernel='convolutional<2,16>'
    elif name.startswith('stride'): kernel=f'convolutional<1,{name[6:]}>'
    elif name.startswith('tiny'): kernel=f'convolutional<0,{name[4:]}>'
    elif spec: kernel=f'network<{h},{width},{name[4:]},{int(quant)}>'
    elif name.startswith('mlp'): kernel=f'network<0,0,{name[3:]}>'
    else: kernel=f'network<1,0,{name[4:]}>'
    track='aug' if tag.startswith('aug') else ('hybrid' if spec else 'net')
    label=('aug' if track=='aug' else 'quant' if quant else '')+name
    if row['seed']!=17: label+='_'+str(row['seed'])
    emit(dict(id=label,kind='net',track=track,kernel=kernel,train=row['train'],arch=name,
              seconds=row['seconds'],seed=row['seed'],tag=tag,h=h,w=width,quant=quant),fp(*packed)+(np.rint(np.sqrt(np.arange(2048)/2048)*127).astype('u1').tobytes() if quant else b''),ref)

if __name__=='__main__':
    records=[]
    images,labels=(a[N:] for a in train())
    for m in ('previous','linear','rect_0','shrink_160','shrink_224','prunerect_160','std_128',
              'lean_160','prunetilt_96','tilt_448','slope12'):
        math_model(m)
    math_model('shrink_224',classes=10)
    for m in ('rect_0','shrink_160','shrink_224','prunerect_160'):
        math_model(m,integer=True)
    if '--math' not in sys.argv:
        import torch
        torch.set_num_threads(2)
        math_model('aug_224')
        for name in ('mlp128','tiny10','tiny12','stride14','stride16','cnn','feat96','augtiny12','augstride16'):
            trials=[r for r in rows('nets') if r['tag'].split('-')[0] in (name,'rect'+name)]
            best=min((r for r in trials if r['seed']==17),key=lambda r:(r['errors'],r['ce']))
            for seed in (SEEDS if not name.startswith('aug') else [17]):
                neural(next(r for r in trials if r['seed']==seed and r['lr']==best['lr'] and r['drop']==best['drop']))
        qnet=[r for r in rows('nets') if r['tag'].startswith('quant')]
        best=min((r for r in qnet if r['seed']==17),key=lambda r:(r['errors'],r['ce']))
        for seed in SEEDS:
            neural(next(r for r in qnet if r['seed']==seed and r['name']==best['name']))
    Path('models/index.json').write_text(json.dumps(records,indent=2)+'\n')
