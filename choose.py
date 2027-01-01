"""Apply the prospective validation rule once, before test access."""
import json
from pathlib import Path
from native import index

def select():
    v=json.loads(Path('results/validation.json').read_text())
    eligible=[r for r in index() if r['track']=='math' and r['ops']['total']<15000 and r['bytes']<16384]
    threshold=min(t['val_errors'] for t in eligible)+3
    eligible=[r for r in eligible if r['val_errors']<=threshold]
    best=min(eligible,key=lambda r:(v[r['id']]['median'],r['val_errors'],r['ops']['total']))
    print('Eligible by accuracy',[(r['id'],r['val_errors'],v[r['id']]['median']) for r in eligible])
    print('Selected',best['id'])
    Path('primary.hpp').write_text(f"""// Generated from the validation decision by choose.py
#pragma once
#include "digit.hpp"
constexpr int model_bytes={best['bytes']};
constexpr char model_file[]="models/{best['id']}.dat";
inline int digit(const Byte* image, const void* model) {{
    return {best['kernel']}(image,model);
}}
""")
    return best['id']

if __name__=='__main__': select()
