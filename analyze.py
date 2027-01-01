"""Post-freeze audit, statistical summaries and observed Pareto sets. No fitting."""
import csv,json,math,subprocess
from pathlib import Path
import numpy as np
from data import data
from freeze import check,digest,LOCK
from evaluate import paired
from native import Bench,index,FLAGS,REF

OUT=Path('results')
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def audit():
    key=check()['primary']
    final=json.loads((OUT/'test.json').read_text())
    assert final['freeze']==digest(LOCK)
    with np.load(data()) as f: x,y=f['x_test'],f['y_test']
    records=index()
    bench=Bench(records)
    pred={r['id']:bench.classify(r,x) for r in records}
    for k,v in pred.items():
        assert np.array_equal(np.bincount(y.astype(int)*10+v,minlength=100).reshape(10,10),final['models'][k]['confusion'])
    for tag,flags in [('plain',REF),('fast',FLAGS)]:
        exe='runs/check-'+tag
        subprocess.run(['g++',*flags.split(),'digit.cpp','-o',exe],check=True)
        out=subprocess.check_output([exe,'models/'+key+'.dat'],input=x.tobytes())
        assert np.array_equal(np.fromstring(out.decode(),sep=' ',dtype=int),pred[key])
    pairs=[]
    for a,b in [(key,k) for k in pred if k!=key]+[
            ('prunetilt_96','previous'),('prunetilt_96','cnn'),('shrink_224','shrink_224_ten'),
            ('prunetilt_96','tilt_448'),('shrink_160','rect_0'),('aug_224','shrink_224'),
            ('augtiny12','tiny12'),('augstride16','stride16')]+[(k,k[:-4]) for k in pred if k.endswith('_int') and k!=key]:
        q=paired(pred[a]==y,pred[b]==y)
        l,u=q.pop('ci')
        pairs.append(dict(first=a,second=b,**q,low_pp=l,high_pp=u,digit_disagreements=int((pred[a]!=pred[b]).sum())))
    write('paired',pairs)
    print('Both standalone binaries and all locked confusion matrices verified.')

def tables():
    final=json.loads((OUT/'test.json').read_text())['models']
    val=json.loads((OUT/'validation.json').read_text())
    rows=[]
    shifted=[]
    for r in index():
        k=r['id']
        t=final[k]
        v=val[k]
        rows.append(dict(model=k,track=r['track'],seed=r.get('seed',''),val_errors=r['val_errors'],
                         val_pct=round(100-r['val_errors']/50,2),test_errors=t['errors'],test_pct=round(100-t['errors']/100,2),
                         trainable=r['train'],bytes=r['bytes'],code_B=v['code'],rodata_B=v['constants'],stack_B=v['stack'],
                         **r['ops'],median_ns=t['median'],p95_ns=t['p95'],train_s=round(r['seconds'],3),
                         ref_val_ns=v['ref_median'],fast_val_ns=v['median'],test_ref_differences=t['vs_portable']))
        shifted.append(dict(model=k,clean=rows[-1]['test_pct'],
                      **{a:round(100*(1-b/(2007 if a=='usps' else 10000)),3) for a,b in t['shifts'].items()}))
    write('measurements',rows)
    write('robustness',shifted)
    pts=[r for r in rows if r['track']!='aug' and r['seed'] in ('',17)]
    frontier=[]
    for axis in ('median_ns','bytes','total'):
        for a in sorted(pts,key=lambda t:t[axis]):
            if not any(b[axis]<=a[axis] and b['test_pct']>=a['test_pct'] and
                       (b[axis]<a[axis] or b['test_pct']>a['test_pct']) for b in pts):
                frontier.append(dict(axis=axis,cost=a[axis],model=a['model'],accuracy=a['test_pct']))
    write('pareto',frontier)
    chart(pts,frontier)

def chart(pts,frontier):
    colors={'math':'#007d73','net':'#4a5ea9','hybrid':'#953d9f','prior':'#77726b'}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 958" width="1100" height="958">',
         '<rect width="100%" height="100%" fill="#fbfcff"/>',
         '<style>text{font-family:system-ui,sans-serif;fill:#17283b;font-size:14px}.h{font-size:26px;font-weight:700}.t{font-size:17px;font-weight:650}.s{fill:#506176;font-size:13px}</style>']
    def text(x,y,s,style='',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{style}">{s}</text>')
    def line(x,y,u,v,color='#dbe4ea',width=1):
        svg.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    text(36,41,'MNIST   /   Accuracy and inference cost','h')
    text(36,68,'Official test accuracy (%)   ·   Unaugmented fits   ·   Seed 17 for neural models   ·   Logarithmic cost axes','s')
    for (k,v),l,x in zip(colors.items(),('Mathematical','Neural','Hybrid','Earlier expressions'),(42,205,322,440)):
        svg.append(f'<circle cx="{x}" cy="99" r="5" fill="{v}"/>')
        text(x+12,104,l)
    svg.append('<circle cx="660" cy="99" r="8" fill="none" stroke="#c96113" stroke-width="2.5"/>')
    text(676,104,'Selected before test')
    line(875,99,910,99,'#007d73',2)
    text(920,104,'Pareto frontier')
    for idx,(key,label,ticks) in enumerate([
          ('median_ns','Median latency  /  ns',[300,500,1000,2000,5000,10000]),
          ('bytes','Packed data  /  bytes',[3500,6000,10000,20000,50000,100000,200000,450000]),
          ('total','Scalar operations  /  image',[9000,14000,25000,50000,100000,200000,400000])]):
        top=159+264*idx
        text(36,top-16,label,'t')
        X=lambda t:85+610*math.log(t/ticks[0])/math.log(ticks[-1]/ticks[0])
        Y=lambda q:top+185*(99.45-q)/2.35
        for y in [97.2,97.6,98,98.4,98.8,99.2]:
            line(85,Y(y),695,Y(y))
            text(73,Y(y)+4,f'{y:.1f}','s','end')
        for x in ticks:
            line(X(x),top,X(x),top+185)
            text(X(x),top+205,f'{x:,}','s','middle')
        front=[f for f in frontier if f['axis']==key]
        for a,b in zip(front,front[1:]):
            line(X(a['cost']),Y(a['accuracy']),X(b['cost']),Y(b['accuracy']),'#007d73',2)
        for a in pts:
            x,y=X(a[key]),Y(a['test_pct'])
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.8" fill="{colors[a["track"]]}" stroke="white"><title>{a["model"]} · {a[key]} · {a["test_pct"]}%</title></circle>')
            if a['model']=='shrink_160_int':
                svg.append(f'<circle cx="{x}" cy="{y}" r="9" fill="none" stroke="#c96113" stroke-width="2.5"/>')
        text(745,top+15,'Efficient fits','t')
        for i,f in enumerate(front):
            yy=top+45+27*i
            text(745,yy,f['model'])
            text(970,yy,f"{f['cost']:,.0f}",'s','end')
            text(1060,yy,f"{f['accuracy']:.2f}%",'','end')
    text(36,934,'Lower cost is to the left. The frontier describes these measurements only. Timing ties can change between runs.','s')
    (OUT/'frontiers.svg').write_text('\n'.join(svg+['</svg>']))

if __name__=='__main__':
    audit()
    tables()
