"""Does source-specific physical A↔B event direction transfer when an
unrelated third role/context changes? Same-state same-cue within every swap,
new owners and identity-disjoint source pool. Diagnostic only, no target.
"""
from __future__ import annotations
import argparse,itertools,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,cmp
from permutation_atlas import fork,ARMS
from expanded_scan import check_pair
PHASES=(1,7,22,34,144,200)
ENTITIES=((16,17),(22,23));CONTEXTS=(18,19,20,21)

def diff(a,b):
    s=np.asarray(a['rows'][0]['spikes'],float).reshape(-1)-np.asarray(b['rows'][0]['spikes'],float).reshape(-1);u=a['mesh']['activity'].astype(float).reshape(-1);v=b['mesh']['activity'].astype(float).reshape(-1);d=u/max(np.linalg.norm(u),1e-30)-v/max(np.linalg.norm(v),1e-30);return s,d

def align(vectors,qual):
    z=[]
    for i,j in itertools.combinations(range(len(vectors)),2):
        a,b=vectors[i],vectors[j];n=np.linalg.norm(a)*np.linalg.norm(b)
        if n>1e-12:z.append(dict(pair=[i,j],cosine=float(a@b/n),equal_count_both=bool(qual[i] and qual[j])))
    return z

def run(seed,root):
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for ph in PHASES:
            while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);groups=[]
            for i,j in ENTITIES:
                rows=[];vectors={m:[] for m in ARMS};mv={m:[] for m in ARMS};qual={m:[] for m in ARMS}
                for c in CONTEXTS:
                    a={m:fork(q,src,(i,j,c),m,seed,anchor,w) for m in ARMS};b={m:fork(q,src,(j,i,c),m,seed,anchor,w) for m in ARMS};ticks+=2*len(ARMS)
                    checks={side:{'fixed':check_pair(v,'fixed','fixed_sham'),'analytic':check_pair(v,'analytic','analytic_sham')} for side,v in [('a',a),('b',b)]};stats={}
                    for m in ARMS:
                        r=cmp(a[m],b[m]);co=r['counts'];
                        if not r['same_sensory'] or not r['same_route'] or co['positive_matched']!=co['common_slots']:raise RuntimeError('same cue role dose')
                        s,d=diff(a[m],b[m]);eq=a[m]['rows'][0]['spike_count']==b[m]['rows'][0]['spike_count'];vectors[m].append(s);mv[m].append(d);qual[m].append(bool(eq));stats[m]=dict(spike_bits=co['whole_spike_changed'],equal_count=bool(eq),mesh_normalized_distance=float(np.linalg.norm(d)))
                    rows.append(dict(context=c,arms=stats,checks=checks))
                groups.append(dict(entities=[i,j],rows=rows,arms={m:dict(spike_alignment=align(vectors[m],qual[m]),mesh_alignment=align(mv[m],qual[m])) for m in ARMS}))
            out.append(dict(phase=ph,groups=groups));print('context',seed,ph,[(m,sum(x['arms'][m]['spike_bits']>0 for g in groups for x in g['rows'])) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,actual_ticks=ticks,history_ticks=history,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w,phases=out)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t));a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
