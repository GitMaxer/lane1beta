"""Blind joint source/context physical readout; count-only matched comparator."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y399.phase import vector,unit,MODES
from ..y381.receipt import unpack
CONTEXTS=('A','D','E');LANES=('mesh_current','spikes','phase_mesh','phase_spikes','source_tags','spike_counts','current_zone_counts')
def _phase(x):
    p=unit(x)
    return np.zeros(np.asarray(x).size) if p is None else p

def representation(rows,lane):
    if len(rows)!=8:raise ValueError('full fixed physical window')
    if lane=='spike_counts':return np.array([unpack(z['lanes']['spikes']).sum(axis=1) for z in rows])
    if lane=='current_zone_counts':return np.array([[int((unpack(z['sources'])==i).sum()) for i in range(2)] for z in rows])
    if lane.startswith('phase_'):
        k='mesh_current' if lane=='phase_mesh' else 'spikes';return np.stack([_phase(vector(z,k)) for z in rows])
    return np.stack([vector(z,lane) for z in rows])

def winner(q,p):
    q=unit(q)
    if q is None:return None
    score=[]
    for key,v in p.items():
        u=unit(v)
        if u is not None:score.append((float(q@u),key))
    score.sort(reverse=True)
    return None if len(score)<2 or score[0][0]-score[1][0]<=1e-12 else score[0][1]

def evaluate(raw,name,pin):
    if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('external raw pin')
    c=json.loads(raw)['capture'];a=c['arms']['factor'];s=a['probe_subjects'];p={(r['source'],r['context'],r['mode']):r for r in a['prototypes']};h={(r['source'],r['context'],r['mode']):r for r in a['read']};expected={(source,ctx,m) for source in s for ctx in CONTEXTS for m in MODES}
    if set(p)!=expected or set(h)!=expected or len(p)!=len(a['prototypes']) or len(h)!=len(a['read']):raise ValueError('incomplete factorial')
    out={}
    for lane in LANES:
        out[lane]={}
        pvec={fam:{(source,ctx):representation(p[source,ctx,fam]['rows'],lane) for source in s for ctx in CONTEXTS} for fam in ('keyed','cal_keyed')}
        for mode in MODES:
            fam='cal_keyed' if mode.startswith('cal_') else 'keyed';rows=[]
            for source in s:
                for ctx in CONTEXTS:
                    w=winner(representation(h[source,ctx,mode]['rows'],lane),pvec[fam]);rows.append(dict(source=source,context=ctx,winner=w,joint=w==(source,ctx),source_correct=w is not None and w[0]==source,context_correct=w is not None and w[1]==ctx,abstained=w is None))
            out[lane][mode]=dict(attempts=len(rows),joint=sum(x['joint'] for x in rows),source_correct=sum(x['source_correct'] for x in rows),context_correct=sum(x['context_correct'] for x in rows),abstained=sum(x['abstained'] for x in rows),rows=rows)
    return dict(name=name,seed=c['manifest']['seed'],new_physical_ticks=0,modes=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
