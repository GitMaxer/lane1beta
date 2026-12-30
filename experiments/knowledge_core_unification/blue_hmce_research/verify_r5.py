#!/usr/bin/env python3
"""Independent raw receipt check of recorded vector bytes, source spans, predictions."""
import argparse,gzip,json,base64
from pathlib import Path
from common_frame import *

def readlines(p):
    with gzip.open(p,'rt')as f:
        for line in f:yield json.loads(line)

def verify(p):
    with np.load(p/'vectors_weights_predictions.npz')as z:
        report=json.loads((p/'report.json').read_text());snap=json.loads((p/'binding_snapshot.json').read_text());rows=list(readlines(p/'source_receipts.jsonl.gz'));base=z['base'];ids={r['source']['source_id']:i for i,r in enumerate(rows)};require(len(ids)==len(rows)==len(base),'source inventory')
        for i,r in enumerate(rows):
            x=r['source'];s=Source(x['source_id'],x['revision'],x['raw'].encode(),tuple(Occurrence(Span(**k['identity']),Span(**k['role']))for k in x['participants']),Span(**x['context']),Span(**x['action']),tuple(Span(**k)for k in x['path']));require(s.receipt_sha()==r['source_sha'],'source sha');require(asha(base[i])==r['base_sha'],'base sha')
        for key,m in {**snap['qualified_maps'],**snap['alignment_maps']}.items():
            b=base64.b64decode(m['b64']);a=np.frombuffer(b,dtype='<f8').reshape(m['shape']);require(fsha(a)==m['sha256'],'map fp64 sha')
        # Cache arrays before verifying per-row bytes; compressed NPZ is not random-row friendly.
        X={v:tuple(z[sp+'__'+v]for sp in ('typed64','physical64'))for v in VARIANTS}
        n=0
        for r in readlines(p/'geometry_receipts.jsonl.gz'):
            i=ids[r['source_id']];a,b=X[r['variant']];require(asha(a[i])==r['typed_sha']and asha(b[i])==r['physical_sha'],'chart sha');n+=1
        require(n==len(rows)*len(VARIANTS),'all geometry receipt bytes')
        for v,(a,b)in X.items():
            for sp,Q in [('typed64',a),('physical64',b)]:
                for t in TASKS:
                    W=z[sp+'__'+v+'__W__'+t];P=z[sp+'__'+v+'__pred__'+t];require(np.array_equal(np.argmax(ridge_apply(Q,W),axis=1),P),'prediction replay')
        return dict(world=p.name,sources=len(rows),geometry_receipts=n,prediction_arrays=len(VARIANTS)*2*len(TASKS),maps=len(snap['qualified_maps']))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('paths',nargs='+',type=Path);p=a.parse_args()
    for path in p.paths:print(to_json(verify(path)),flush=True)
