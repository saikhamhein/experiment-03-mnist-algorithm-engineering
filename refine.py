"""Control the regularization and residual search geometry by coordinate scaling."""
import pairs,sparse
from data import train
from tilt import warp

if __name__=='__main__':
    x,y=train()
    pairs.x=sparse.x=x
    pairs.y=sparse.y=y
    spec=dict(h=6,w=4)
    pairs.grow('stdrect',spec,[0,64,160,224,272],scale=1.)
    sparse.grow('stdrecteach',spec,[48,96,144,176],scale=1.)
    pairs.grow('shrink',spec,[0,64,160,224,272],gain=.5,scale=.5)
    sparse.x=warp(x)
    sparse.grow('warpeach',spec,[48,96,144],scale=1.)
