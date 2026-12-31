"""Blue Wave19 matched source class-only control (not a native run).

The observed source posterior, not an answer token, determines the control.
Both soft and hard-class carriers use the identical orthonormal source basis.
No decoder, organism, owner revision, training or physical tick is involved.
"""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

PIN='06ba27d3f1b53a0b3b6b603e93d13960c1049ea88df654f64e1ec5b2b88a88ac'
SOURCE=Path(__file__).resolve().parents[1]/'blue_wave19_context_source'/'preflight_learned.json'

def paired_directions(p,basis,*,min_margin=1e-8):
    p=np.asarray(p,dtype=float);basis=np.asarray(basis,dtype=float)
    if (p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or abs(float(p.sum())-1)>1e-8
            or basis.shape!=(3,64) or not np.isfinite(basis).all() or np.max(abs(basis@basis.T-np.eye(3)))>1e-9
            or type(min_margin) not in (int,float) or not np.isfinite(min_margin) or not 0<min_margin<=1):
        raise ValueError('finite qualified source posterior/basis/policy')
    order=np.argsort(p);winner=int(order[-1]);gap=float(p[winner]-p[order[-2]])
    if gap<=min_margin:return None
    a=(p-1/3)@basis;h=(np.eye(3)[winner]-1/3)@basis
    na,nh=np.linalg.norm(a),np.linalg.norm(h)
    if min(na,nh)<=1e-12:return None
    return a/na,h/nh,winner

def audit(raw):
    if sha256(raw).hexdigest()!=PIN:raise ValueError('exact archived preflight required')
    panels=json.loads(raw);out=[]
    if [r['seed'] for r in panels]!=[11303,11311]:raise ValueError('exact donor seeds')
    for r in panels:
        src=r['source'];rows=src['posterior_rows'];seed=r['seed']
        if len(rows)!=27 or {tuple(x['visible']) for x in rows}!={(a,b,c) for a in range(3) for b in range(3) for c in range(3)}:
            raise ValueError('complete independent source tuple panel')
        basis=np.linalg.qr(np.random.default_rng(seed+91).normal(size=(64,3)))[0].T
        held={tuple(x) for x in src['held_transversal']};a=[];h=[];classes=[];held_deltas=[]
        for row in rows:
            pair=paired_directions(row['posterior'],basis)
            if pair is None:raise ValueError('source support refusal retained; no full comparator')
            v,w,k=pair;a.append(v);h.append(w);classes.append(k)
            if tuple(row['visible'][:2]) in held:held_deltas.append(float(np.linalg.norm(v-w)))
        a=np.array(a);h=np.array(h);d=np.linalg.norm(a-h,axis=1)
        out.append(dict(seed=seed,source_pin=src['source_pin'],visible_tuples=len(rows),held_tuples=len(held_deltas),
                        source_class_counts=[classes.count(i)for i in range(3)],
                        distinct_soft_directions_at_1e_10=len(set(map(tuple,np.round(a,10)))),
                        max_soft_hard_l2=float(d.max()),max_held_l2=max(held_deltas),
                        max_gram_difference=float(np.max(abs(a@a.T-h@h.T))),native_ticks=0))
    return dict(status='ARCHIVED_SOURCE_POSTERIOR_NEAR_CLASS_ONLY',read_only=True,not_native_qualification=True,
                source_sha256=PIN,controls='same orthonormal 3x64 source basis, same unit norm; no answer token used',panels=out)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.write_text(json.dumps(audit(SOURCE.read_bytes()),indent=2,sort_keys=True)+'\n')
