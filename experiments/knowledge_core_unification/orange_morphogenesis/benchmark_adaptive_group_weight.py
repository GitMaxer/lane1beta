"""M266 CAL-only interpolation of same-receipt predictive group weights.
Exponent alpha controls total geometry mass per source group as n^alpha;
0 equal groups, 1 row-uniform. All options have same total FIT mass and
actor-balanced CAL. No changes to factual evidence group independence.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .grouped_derived_field import GroupedDerivedField
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..hkb.relation_example import event
from ..global_merge.experience_core import ExperienceCore

def run(seed,rs,X,Y,B,G,C):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups);sets=[groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):]]
    def selected(gs,imbalanced):
        return [list(np.random.default_rng(seed+int(sha256(str(g).encode()).hexdigest()[:8],16)).permutation(np.flatnonzero(G==g))[:(8 if j<12 else 1) if imbalanced else 4]) for j,g in enumerate(gs)]
    fit,cal=selected(sets[0],True),selected(sets[1],False);held=np.flatnonzero(np.isin(G,sets[2]));prior=np.tanh(B[:,1]);target=np.tanh(Y);pins={r['id']:r['pin'] for r in rs};scope='kit-signed-motion';context='prior-to-future-grouped-v1';predicate='observed-motion'
    def identity(i):return 'motion-'+sha256((pins[C[i]]+':'+str(int(i))).encode()).hexdigest()
    def enc(v):
        f={};levels={}
        for j,z in enumerate(v):
            a=float(z);f[LABELS[j]]=[max(-a,0),1-abs(a),max(a,0)];levels[LABELS[j]]=int(np.floor(63*abs(a)))
        return f,levels
    def packet(i,part):
        a,al=enc(prior[i]);b,bl=enc(target[i]);key=identity(i)
        return event(key,str(G[i]),key,predicate,'sensor',partition=part,scope=scope,context=context,time=int(i),before=a,after=b,before_levels=al,after_levels=bl)
    fi=[i for a in fit for i in a];ca=[i for a in cal for i in a];ids=fi+ca;body=KnowledgeBody('kit-grouped-source-v1',[identity(i) for i in ids]+['sensor'],{predicate:('prior','future')},deep_limit=4096);core=ExperienceCore(body,'grouped-packet-derived',scope=scope);receipts=tuple(c.receipt for c in core.revise(tuple(packet(i,'fit') for i in fi)+tuple(packet(i,'validate') for i in ca),expected_digest=core.digest()));assert len(receipts)==len(ids);mapping=dict(zip(ids,receipts));qual=dict(expected_generation=core.digest(),scope=scope,context=context,predicate=predicate)
    _,rev,cnt=np.unique(G[held],return_inverse=True,return_counts=True);w=1./cnt[rev];q=prior[held];z=target[held]
    def score(p):
        e=np.mean((p-z)**2,axis=1);base=np.mean((q-z)**2,axis=1);return dict(group_mse=float(np.average(e,weights=w)),window_mse=float(e.mean()),harm_count=int((e>base+1e-12).sum()),correction_l2sq=float(np.average(np.sum((p-q)**2,axis=1),weights=w)))
    out={'prior':score(q)};r=tuple(mapping[i] for i in ids)
    for key,balance,adaptive in [('group_balanced',True,False),('row_uniform',False,False),('adaptive',True,True)]:
        t=time.perf_counter();m=GroupedDerivedField(core,r,group_balance=balance,adaptive_weight=adaptive,**qual);elapsed=time.perf_counter()-t;p=m.predict(core,q,expected_generation=core.digest());out[key]=dict(**score(p),fit_rows=m.fit_rows,cal_rows=m.cal_rows,fit_groups=m.fit_groups,cal_groups=m.cal_groups,rank=m.rank,ridge=m.ridge,weight_power=m.weight_power,cal_loss=m.cal_loss,build_seconds=elapsed)
    return dict(seed=seed,held_groups=len(sets[2]),held_windows=len(held),actual_receipts=len(receipts),fit_window_counts=[len(a) for a in fit],arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[]
    for seed in (266101,266111,266121,266131,266141,266151):
        q=run(seed,rs,X,Y,B,G,C);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual source HKB group predictive weight exponent CAL-only, equal total FIT mass, fixed group and row controls, held all actor-independent per panel; no fact authority change',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
