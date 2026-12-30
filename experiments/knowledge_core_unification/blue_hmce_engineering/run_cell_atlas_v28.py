#!/usr/bin/env python3
"""Controlled source-only cell lifecycle; frozen V25 expansion fixture + new context drift fixture."""
import argparse,base64,gzip,json
from pathlib import Path
from itertools import product
import numpy as np
from cell_atlas_v28 import CellAtlas
from expandable_property_chart_v25 import ExpandableChart,Config,FAMILIES
from run_expandable_property_chart_v25 import panel,serial
from run_bridge_lifecycle_v21 import registry,name
from crossed_v7 import Source,parse
from typed_geometry import require,sha,canon
from bridge_lifecycle_v21 import CONTEXTS

def drift(reg,w,held_shift=False):
    fit=[];held=[]
    # Prefix original law; new context-specific relation reverses metal/wood
    # in context1 only. Last windows restore original. All refs disjoint.
    shifted=w in (2,3)
    for i,sp,g in reg.groups:
        if i!=w:continue
        for c,j,o in product(range(2),range(2),range(2)):
            kind=('metal','wood')[j];texture=('smooth','rough')[j];mass=(2,8)[j^(shifted and c==1)^(held_shift and sp=='heldout' and w==3 and c==0)]
            def ent(r):return f'{name(r)} ref {r} mass {mass} tags {kind} {texture}'
            x,y=ent(g[o]),ent(g[1-o]);line=f'{x} sent a parcel to {y}.'if sp!='heldout'else f'{y} received a parcel from {x}.'
            raw=f'{CONTEXTS[c]} file: {line} Report the {"recipient"if o else"sender"} mass.'.encode();require(parse(raw)is not None,'exact literal grammar');s=Source('v25-'+sha(raw)[:32],0,raw,sp,'controlled_context_drift',w,'mass');(held if sp=='heldout'else fit).append(s)
    return tuple(fit),tuple(held)

def run():
    reg=registry();q=np.random.default_rng(2801).normal(size=64).astype(np.float32);scenarios={}
    for scenario,generator in [('expansion',panel),('context_drift',drift),('held_only_shift',lambda reg,w:drift(reg,w,True))]:
        c=CellAtlas(ExpandableChart(reg));out=[];source=[];original=None
        for w in range(6):
            train,held=generator(reg,w);r=c.observe(train,w);d=c.diagnostic(held,q);source.extend(serial(x)for x in (*train,*held));require(d['native_vector_sha']==sha(q.tobytes()),'native64 bytes exact')
            if w==1:original=[c.schema.descriptor(m)for m in c.schema._windows[0]]
            if w>1:require(original==[c.schema.descriptor(m)for m in c.schema._windows[0]],'stable old identity and typed descriptor')
            out.append(dict(window=w,admission=r,diagnostic=d,old_descriptor_exact=w>=1))
        scenarios[scenario]=dict(windows=out,source_receipts=source,final_snapshot=c.snapshot())
    return dict(scope='detached literal property source controlled two scenarios; no native owner, no answer, no token',registry=reg.digest,native_q_b64=base64.b64encode(q.tobytes()).decode(),native_q_sha=sha(q.tobytes()),scenarios=scenarios,native_updates=0,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--full',required=True,type=Path);a=p.parse_args();d=run();data=canon(d);a.full.write_bytes(gzip.compress(data,compresslevel=9,mtime=0));out=dict(scope=d['scope'],native_q_sha=d['native_q_sha'],raw_sha=sha(data),gzip_sha=sha(a.full.read_bytes()),native_updates=0,release_permitted=False,scenarios={})
    for name,s in d['scenarios'].items():
        out['scenarios'][name]=dict(source_count=len(s['source_receipts']),snapshot_sha=s['final_snapshot']['sha256'],windows=[dict(window=x['window'],capacity=x['admission']['capacity'],old_descriptor_exact=x['old_descriptor_exact'],metrics={k:{p:{t:v for t,v in y.items()if t!='rows'}for p,y in z.items()}for k,z in x['diagnostic']['metrics'].items()},baseline_v25=x['diagnostic']['baseline_v25'])for x in s['windows']]);
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps({s:[(w['window'],w['metrics']['kind:A_to_B'],w['metrics']['texture:A_to_B'])for w in x['windows']]for s,x in out['scenarios'].items()},sort_keys=True))
if __name__=='__main__':main()
