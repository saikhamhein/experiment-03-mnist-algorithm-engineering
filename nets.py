"""Neural controls with validation-only checkpointing, including a cheap two-conv model."""
import json,sys,time
import numpy as np
import torch
from torch import nn
from data import train,N,SEEDS
from screen import quality
from features import extract,quant_features

# Ordered operations, so export can fold normalization into each preceding layer.
def build(name,d=0,drop=.2):
    layers=[]
    def conv(i,o,k,stride=1,pool=False):
        layers.extend([nn.Conv2d(i,o,k,stride),nn.BatchNorm2d(o),nn.ReLU()])
        if pool: layers.append(nn.MaxPool2d(2))
    def dense(i,o):
        layers.extend([nn.Linear(i,o),nn.BatchNorm1d(o),nn.ReLU(),nn.Dropout(drop)])
    if name.startswith('feat'):
        h=int(name[4:])
        layers.append(nn.Dropout(drop*.5))
        dense(d,h)
    elif name.startswith('mlp'):
        h=int(name[3:])
        layers.append(nn.Flatten())
        dense(784,h)
    elif name.startswith('pool'):
        h=int(name[4:])
        layers.extend([nn.AvgPool2d(2),nn.Flatten()])
        dense(196,h)
    elif name.startswith('tiny'):
        o=int(name[4:])
        layers.append(nn.AvgPool2d(2))
        conv(1,8,3,2)
        conv(8,o,3,2)
        layers.extend([nn.Flatten(),nn.Dropout(drop)])
        h=4*o
    elif name.startswith('stride'):
        o=int(name[6:])
        conv(1,8,4,2,True)
        conv(8,o,3)
        layers.extend([nn.Flatten(),nn.Dropout(drop)])
        h=16*o
    elif name=='cnn':
        conv(1,8,3,1,True)
        conv(8,16,3,1,True)
        layers.append(nn.Flatten())
        dense(400,32)
        h=32
    else: raise ValueError(name)
    layers.append(nn.Linear(h,10))
    return nn.Sequential(*layers).to(memory_format=torch.channels_last)

def learn(x,y,name,seed,lr=.006,drop=.2,epochs=24,spec=None,aug=None):
    start=time.perf_counter()
    torch.manual_seed(seed)
    feature=name.startswith('feat')
    if feature:
        z=quant_features(x) if spec.get('quant') else extract(x,**spec)
        mu=z[:N].mean(0,dtype='d').astype('f')
        std=(z[:N]-mu).std()
        images=torch.from_numpy((z-mu)/std)
    else:
        images=torch.from_numpy(x[:,None]).float()/255
    labels=torch.from_numpy(y)
    net=build(name,images.shape[1],drop)
    opt=torch.optim.AdamW(net.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best=(1e9,1e9)
    history=[]
    for epoch in range(epochs):
        net.train()
        samples=images if aug is None else torch.from_numpy(aug(epoch+1)[:,None]).float()/255
        for i in torch.randperm(N).split(512):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(samples[i]),labels[i])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.inference_mode():
            scores=torch.cat([net(b) for b in images[N:].split(512)]).numpy()
            q=quality(scores,y[N:])
            history.append(q['errors'])
            if (q['errors'],q['ce']) < best:
                best=(q['errors'],q['ce'])
                state={k:v.numpy().copy() for k,v in net.state_dict().items()}
                if feature: state.update(mu=mu,std=std)
    tag=('aug' if aug else '')+('quant' if spec and spec.get('quant') else 'rect' if spec and spec['w']==4 else '')+f'{name}-{lr}-{drop}-{seed}'
    np.savez('runs/'+tag,**state)
    params=sum(p.numel() for p in net.parameters())
    row=dict(tag=tag,name=name,seed=seed,lr=lr,drop=drop,spec=spec,train=params,
             errors=best[0],ce=best[1],history=history,seconds=time.perf_counter()-start)
    print(row,flush=True)
    with open('results/nets.jsonl','a') as f: print(json.dumps(row),file=f)

if __name__=='__main__':
    torch.set_num_threads(3)
    x,y=train()
    if sys.argv[1]=='pilot':
        for name,lr,p in [('stride16',.006,.2),('tiny12',.006,.1),('pool34',.005,.12),
                          ('mlp128',.004,.25),('mlp96',.008,.3),('pool32',.009,.2),
                          ('tiny12',.012,0.),('stride16',.012,.35),('cnn',.004,.3),('cnn',.009,.2)]:
            learn(x,y,name,17,lr,p)
