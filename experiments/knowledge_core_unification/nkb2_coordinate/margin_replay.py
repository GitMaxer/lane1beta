"""Independent *offline* full-vocabulary replay of actual paired source rows.
No native ticks, fitting, output target, or token-level public data. Requires
private Y575 weights and actual source-transport archive from this protocol.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(28461,28463)


def run(seed,root):
    p=root/f'{seed}-receiver.json';d=json.loads(p.read_text())
    if d['status']!='complete':return dict(status='receiver_not_complete',rows=0)
    W_all=torch.load(root/f'{seed}.weights_local.pt',map_location='cpu',weights_only=True)
    W=W_all[d['projector']];assert tuple(W.shape)==(516,50257) and data_sha256(W)==d['projector']
    del W_all
    observed={};count=0
    for a in d['attempts']:
        if a['mode'] not in ('observe','CB','swap_CB'):continue
        for row in a['result']['rows']:
            x=torch.from_numpy(np.frombuffer(bytes.fromhex(row['x']['data']),dtype=row['x']['dtype']).copy()).to(W)
            with torch.no_grad():s=x@W
            assert data_sha256(s)==row['scores_sha'] and int(s.argmax())==row['winner'],'archived full-vocab replay mismatch'
            winner=int(s.argmax());margin=float(s[winner]-torch.topk(s,2).values[1]);count+=1
            observed[(a['case_id'],a['mode'],row['position'])]=(winner,margin)
    pairs={}
    for (cid,mode,pos),(w,m) in observed.items():
        if mode!='CB' or (cid,'swap_CB',pos) not in observed:continue
        other,sm=observed[cid,'swap_CB',pos];base,bm=observed[cid,'observe',pos]
        if pos and any(observed.get((cid,'CB',i),(None,))[0]!=observed.get((cid,'swap_CB',i),(None,))[0] for i in range(pos)):continue
        pairs.setdefault(pos,[]).append((m,sm,bm,w==other,w==base))
    return dict(status='exact_archived_full_vocab_replay',rows=count,positions={str(i):dict(n=len(v),mean_margin_correct=float(np.mean([x[0]for x in v])),mean_margin_swap=float(np.mean([x[1]for x in v])),mean_margin_observe=float(np.mean([x[2]for x in v])),min_correct=min(x[0]for x in v),min_swap=min(x[1]for x in v),mean_abs_correct_swap_delta=float(np.mean([abs(x[0]-x[1])for x in v])),same_winner=sum(x[3]for x in v),same_observe_winner=sum(x[4]for x in v))for i,v in pairs.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps({str(s):run(s,a.private)for s in SEEDS},allow_nan=False,indent=2)+'\n')
