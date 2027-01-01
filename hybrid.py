from data import train
from nets import learn
import torch
if __name__=='__main__':
    torch.set_num_threads(2)
    x,y=train()
    for width,lr,p in [(24,.006,.15),(64,.008,.2),(96,.005,.25)]:
        learn(x,y,'feat'+str(width),17,lr,p,spec=dict(h=6,w=4))
