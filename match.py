"""Finer operation match to the compact polynomial."""
import torch
from nets import learn
from data import train
if __name__=='__main__':
    torch.set_num_threads(2)
    x,y=train()
    for lr,p in [(.006,.05),(.012,0.)]:
        learn(x,y,'tiny10',17,lr,p)
