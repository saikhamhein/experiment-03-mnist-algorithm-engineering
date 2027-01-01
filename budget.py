"""Scalar graph counts. Every comparison, including final argmax, is included."""
from collections import Counter

def budget(r):
    c=Counter(add=0,mul=0,div=0,sqrt=0,trans=0,compare=9,lookup=0,shift=0)
    h,w,p=r.get('h',0),r.get('w',0),r.get('p',0)
    d=h*w*8
    kind=r['kind']
    if h:
        n=12*min(12,2*w+2)
        # Four half-waves (two negations), four mins, eight subtractions.
        c.update(add=16*n,compare=8*n)
        cells=(12+h)*w*8
        omit=8*((24 if w==6 else 0)+(2*w if h==6 else 0))
        c.update(add=3*cells-omit,mul=cells)
        c.update(add=d)
        if kind=='integer' or r.get('quant'):
            c.update(div=d//8,mul=d,add=d,shift=d,lookup=d)
        else: c.update(div=d,sqrt=d)
        if r.get('tilt'):
            # 144 moment samples, row reductions, shared products, then 26 shifts.
            c.update(add=312,mul=168+3)
            c.update(add=26*(7+22),mul=26*(2+44),div=26,compare=52,shift=26,lookup=26)
    def affine(n,outputs,points=1,act=True):
        c.update(add=points*n*outputs,mul=points*n*outputs,
                 compare=points*outputs if act else 0)
    if kind=='net':
        name=r['arch']
        if name.startswith(('pool','tiny')): c.update(add=588)
        if name.startswith('tiny'):
            o=int(name[4:])
            affine(9,8,36)
            affine(72,o,4)
            d=4*o
        elif name.startswith('stride'):
            o=int(name[6:])
            affine(16,8,144)
            affine(72,o,16)
            d=16*o
        elif name=='cnn':
            affine(9,8,676)
            affine(72,16,100)
            affine(400,32)
            d=32
        else:
            k=int(name[3:] if name.startswith('mlp') else name[4:])
            affine(d or (784 if name.startswith('mlp') else 196),k)
            d=k
        affine(d,10,act=False)
    elif kind=='separate':
        affine(d+p,10,act=False)
        c.update(mul=10*p)
    else:
        affine(d+p,r['classes'],act=False)
        c.update(mul=p)
        if kind=='integer': c.update(mul=9)
    return dict(c,total=sum(c.values()))
