from nets import learn
from data import train
import torch
if __name__=='__main__':
    torch.set_num_threads(2)
    x,y=train()
    for n,lr,p in [('feat16',.008,.25),('feat48',.004,.35),('feat64',.008,.2)]:
        learn(x,y,n,17,lr,p,spec=dict(h=5,w=5))
    for lr,p in [(.006,.15),(.012,.3)]:
        learn(x,y,'stride14',17,lr,p)
