#!/usr/bin/env python3
"""Replay every raw R7 source/actual tangent/output and readout prediction."""
from radial_transport import *
import base64

def readlines(p):
    with gzip.open(p,'rt')as f:
        for l in f:yield json.loads(l)

def verify(p):
    with np.load(p/'vectors_weights_predictions.npz')as z:
        report=json.loads((p/'report.json').read_text());snap=json.loads((p/'binding_snapshot.json').read_text());rows=list(readlines(p/'source_receipts.jsonl.gz'));base=z['base'];ids={r['source']['source_id']:i for i,r in enumerate(rows)};require(len(ids)==len(rows)==len(base),'source inventory');sources=[]
        for i,r in enumerate(rows):
            x=r['source'];s=Source(x['source_id'],x['revision'],x['raw'].encode(),tuple(Occurrence(Span(**k['identity']),Span(**k['role']))for k in x['participants']),Span(**x['context']),Span(**x['action']),tuple(Span(**k)for k in x['path']));require(s.receipt_sha()==r['source_sha'],'source sha');require(asha(base[i])==r['base_sha'],'base sha');sources.append(s)
        m=Radial(report['seed']);m.fit(*[[(sources[i],base[i])for i,r in enumerate(rows)if r['gold']['split']==split]for split in ('fit','cal')]);require(to_json(m.snapshot())==to_json(snap) and m.gate()==report['adaptive_gate'],'exact fitted map and gate replay')
        charts=[m.charts(s,base[i])for i,s in enumerate(sources)];X={v:z[v]for v in VARIANTS};n=0
        for r in readlines(p/'geometry_receipts.jsonl.gz'):
            i=ids[r['source_id']];v=r['variant'];out,t,ctl=m.allocate(sources[i],base[i],v,charts[i]);require(asha(out)==r['output_sha']==asha(X[v][i])and asha(t)==r['tangent_sha'],'output and tangent exact replay');require(all(to_json(a)==to_json(r[k])for k,a in ctl.items()),'actual dose receipt replay');n+=1
        require(n==len(rows)*len(VARIANTS),'all geometry receipts')
        for v,Q in X.items():
            for task in TASKS:require(np.array_equal(np.argmax(ridge_apply(Q,z[v+'__W__'+task]),axis=1),z[v+'__pred__'+task]),'prediction replay')
        return dict(world=p.name,sources=len(rows),geometry_receipts=n,prediction_arrays=len(VARIANTS)*len(TASKS))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args()
    for path in a.paths:print(to_json(verify(path)),flush=True)
