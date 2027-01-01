"""Fixed synthetic geometry comparisons; no physical organism or language proof."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from ziwago.memory.native_knowledge_core import Event, HarmonicCode, Layout, NativeKnowledgeCore, ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView, DirectionExample

SEEDS=(28461,28463)
LAYOUTS=((24,24,16),(16,32,16),(20,20,24))


class Owner:
    def __init__(self):self.moe_cortex=SimpleNamespace(n_columns=1)


def acquire(bank,key,h,tick):
    p=bank.plan(h,[1.],[0.],[.5]*4,1)
    assert bank.acquire(key,h,p,Event(h.fingerprint,tick,0,1,1,.95,True))


def recombination(seed,width,roles):
    rng=np.random.default_rng(seed);lay=Layout(roles,width);bank=NativeKnowledgeCore(1,lay,capacity=12,seed=seed)
    for i in range(12):acquire(bank,f'p{i:02}',HarmonicCode.from_fields(lay,[rng.normal(size=n) for n in lay.roles]),i+1)
    pages=bank.pages;v=CoordinateView(Owner(),bank);pin=bank.fingerprint()
    conditions=[]
    for sigma in (0.,.10,.25,.50):
        rows={m:dict(exact=0,correct_fields=0,refused=0,wrong_complete=0,elapsed=0.) for m in ('row64','nkb_page','factor_top1','coordinate')}
        # Fixed 96 held combinations, every role from a distinct stored page.
        for _ in range(96):
            target=tuple(map(int,rng.choice(12,3,replace=False)))
            q=HarmonicCode.from_fields(lay,[pages[j].code.fields[i]+rng.normal(0,sigma,n) for i,(j,n) in enumerate(zip(target,lay.roles))])
            def score(mode,fn):
                start=perf_counter();r=fn();a=rows[mode];a['elapsed']+=perf_counter()-start
                if r is None:a['refused']+=1;return
                correct=sum(i==j for i,j in zip(r,target));a['correct_fields']+=correct;a['exact']+=int(correct==3);a['wrong_complete']+=int(correct!=3)
            def cosine_panel():
                mat=np.stack([p.payload[:64] for p in pages])
                return np.stack([mat[:,lay.slices[i]]@q.fields[i] for i in range(3)])
            def row64():
                j=int(np.argmax(cosine_panel().sum(axis=0)))
                return (j,j,j)
            def native_page():
                activation=bank.plan(q,[1.],[0.],[.5]*4,1)
                r,_=bank.recall(q,activation,limit=1,threshold=-1.)
                j=int(r[0].page.key[1:]);return (j,j,j)
            def factor_top1():
                return tuple(map(int,np.argmax(cosine_panel(),axis=1)))
            def coordinate():
                lease=v.infer_coordinate(q,threshold=.20,margin=.05)
                if lease is None:return None
                refs=lease.addresses;h=v.validate(lease)
                for i,a in enumerate(refs):assert h.fields[i].tobytes()==bank.pages[int(a.key[1:])].code.fields[i].tobytes()
                return tuple(int(a.key[1:]) for a in refs)
            for m,fn in [('row64',row64),('nkb_page',native_page),('factor_top1',factor_top1),('coordinate',coordinate)]:score(m,fn)
        conditions.append(dict(noise_std=sigma,queries=96,arms=rows))
    assert bank.fingerprint()==pin
    # Serialized metadata only; not a claim about Python heap/RSS.
    metadata=[{k:x for k,x in p.items() if k!='payload'} for p in bank.state()['pages']]
    return dict(seed=seed,width=width,roles=list(roles),pages=len(pages),page_bytes=bank.page_bytes,controller_bytes=bank.controller_bytes,operator_map_bytes=bank.operator.mapping_bytes,
                page_metadata_json_bytes=len(json.dumps(metadata,separators=(',',':')).encode()),additional_durable_pages=0,bank_exact=True,conditions=conditions)


def orientation(seed,width):
    rng=np.random.default_rng(seed+99);lay=Layout(width=width);bank=NativeKnowledgeCore(1,lay,capacity=40,seed=seed)
    no,nr,nc=lay.roles
    # Two fixed independent tangent directions and relation coordinates.
    R=np.linalg.qr(rng.normal(size=(nr,2)))[0].T;D=np.linalg.qr(rng.normal(size=(no,2)))[0].T;C=rng.normal(size=nc)
    pairs=[];tick=0
    for pair in range(16):
        kind=pair%2;z=rng.normal(size=no);z-=D.T@(D@z);z/=np.linalg.norm(z)
        end=z+.55*D[kind];keys=[]
        for label,obj in [('origin',z),('destination',end)]:
            tick+=1;k=f'{pair:02}-{label}';acquire(bank,k,HarmonicCode.from_fields(lay,[obj,R[kind],C]),tick);keys.append(k)
        pairs.append(tuple(keys))
    v=CoordinateView(Owner(),bank);ctx=v.address(pairs[0][0],'context');rels=[v.address(pairs[i][0],'relation') for i in (0,1)]
    addr=lambda k:v.address(k,'object')
    examples=[DirectionExample(addr(a),addr(b),rels[i%2],ctx) for i,(a,b) in enumerate(pairs[:8])]
    ori=v.fit_orientation(examples,rank=2);pin=bank.fingerprint()
    # Orthogonal map on relation basis preserves singular values and all
    # canonical H64 Grams; breaks relation→direction alignment only.
    Q=np.linalg.qr(rng.normal(size=(nr,nr)))[0];sham=Q@ori.relation_basis
    scores=[]
    for i,(a,b) in enumerate(pairs[8:],8):
        x,y=addr(a),addr(b);r=rels[i%2]
        fwd=v.orientation_score(ori,x,y,r,ctx);rev=v.orientation_score(ori,y,x,r,ctx)
        px=next(p.code.fields[0] for p in bank.pages if p.key==a);py=next(p.code.fields[0] for p in bank.pages if p.key==b);delta=py-px
        pred=R[i%2]@sham@ori.object_basis;ss=float(pred@delta/(np.linalg.norm(pred)*np.linalg.norm(delta)))
        scores.append(dict(fwd=fwd,rev=rev,sham_fwd=ss,sham_rev=-ss,symmetric=float(px@py)))
    assert bank.fingerprint()==pin
    singular=np.linalg.svd(ori.relation_basis@ori.object_basis,compute_uv=False)
    sham_singular=np.linalg.svd(sham@ori.object_basis,compute_uv=False)
    return dict(seed=seed,width=width,fit_pairs=8,held_pairs=8,operator_bytes=ori.operator_bytes,rank=ori.object_basis.shape[0],
                held_direction_correct=sum(x['fwd']>x['rev'] for x in scores),sham_direction_correct=sum(x['sham_fwd']>x['sham_rev'] for x in scores),
                symmetric_ties=len(scores),singular_residual=float(np.max(abs(singular-sham_singular))),scores=scores,bank_exact=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=dict(origin='synthetic_contract_geometry',recombination=[],orientation=[])
    for seed in SEEDS:
        for width in (256,512):
            for roles in LAYOUTS:r['recombination'].append(recombination(seed,width,roles))
            r['orientation'].append(orientation(seed,width))
    a.out.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':main()
