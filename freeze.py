"""Build an immutable manifest before opening either external evaluation split."""
import hashlib, json,datetime,platform,subprocess
from pathlib import Path
import numpy,scipy,cv2
from native import index,FLAGS,CPU

LOCK=Path('freeze.json')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check():
    frozen=json.loads(LOCK.read_text())
    for p,h in frozen['sha256'].items():
        if digest(p)!=h: raise ValueError('Changed frozen input '+p)
    return frozen

if __name__=='__main__':
    from choose import select
    if LOCK.exists(): raise SystemExit('Already frozen. Use an independent directory for a new experiment.')
    assert digest('PROTOCOL.md')==Path('protocol.sha256').read_text().split()[0]
    primary=select()
    v=json.loads(Path('results/validation.json').read_text())
    assert all(v[t['id']]['vs_fit']==v[t['id']]['portable_vs_fit']==0 for t in index())
    files=[Path(f) for f in ('PROTOCOL.md','protocol.sha256','train.sh','results/validation.json')]
    for pat in ('*.hpp','*.cpp','*.py','models/*.dat','models/index.json'):
        files.extend(Path('.').glob(pat))
    lock=dict(created=datetime.datetime.now().astimezone().isoformat(),primary=primary,
              flags=FLAGS,core=CPU,machine=platform.platform(),python=platform.python_version(),
              numpy=numpy.__version__,scipy=scipy.__version__,opencv=cv2.__version__,
              compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
              cpu=next(s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
              sha256={str(f):digest(f) for f in sorted(files)})
    LOCK.write_text(json.dumps(lock,indent=2)+'\n')
    print('Lock',digest(LOCK))
