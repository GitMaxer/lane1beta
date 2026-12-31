"""M184 explicit declared origin negative controls over actual HAPT frames.
Origin labels are simulated attestations, not measured source lineage.
Unknown or common origin cannot increase independent vote count.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_transcript_native_flat import data
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS
from .demonstration_transcript import admit
from .origin_bound_transcript import register_origins,admit_origin,resolve_origin
from .intervention_geometry import _pin

def run(seed,events,users,ids,rep,grammar,lexical):
    a,reg,o,evidence,frames,kw,train,qrows=data(None,seed,events,users,ids,rep,grammar,lexical)
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));demo=set(map(str,u[20:23]));shared=set(map(str,u[20:22]))
    inv={r.group:r for r in frames.rows};physical={k:a._physical(r.raw) for k,r in inv.items()};charts={(c.state,c.goal):c for c in o.charts}
    modes=('independent','common','partial','unknown');origins={}
    for mode in modes:
        roots=[]
        for r in frames.rows:
            if r.role!='demonstration':continue
            k=r.participant if mode=='independent' else 'shared-all' if mode=='common' else None if mode=='unknown' else 'shared-two' if r.participant in shared else r.participant
            roots.append((r.group,k))
        origins[mode]=register_origins(a,roots,expected_frames=kw['expected_frames'],attestation_pin=_pin(('simulated-origin-attestation',seed,mode)))
    res={m:{k:dict(candidate=0,admitted=0,refused=0,exact=0,changed_origin_rejected=0) for k in ('true','misleading')} for m in modes}
    for r in qrows:
        req,cg=r['request'],r['cg'];cur,x=physical[cg[0]]
        actual=next(g for b,g in charts if b==cur and r['receipt'].field==tuple(map(float,charts[b,g].predict(x))))
        for kind,g in [('true',actual),('misleading',next(h for h in GOALS if h not in (cur,actual)))]:
            # Try all three distinct participants, including physically
            # unqualified windows, no shortcut using intention labels.
            trace=[]
            for p in u[20:23]:
                for a0 in (a0 for a0,(s,t) in STATES.items() if s==g):
                    ds=events[p,a0]['source'];trace.append(ds)
                    if physical[ds][0] is not None:break
            tg=tuple(trace);base=admit(a,req,cg,tg,**kw)
            if base is None:continue
            for mode in modes:
                rr=res[mode][kind];rr['candidate']+=1;origin=origins[mode];op=origin.digest()
                p=admit_origin(a,origin,req,cg,tg,expected_origin=op,min_roots=2,**kw)
                if p is None:rr['refused']+=1;continue
                rr['admitted']+=1;z=resolve_origin(a,origin,p,req,cg,tg,expected_receipt=p.digest(),expected_origin=op,min_roots=2,**kw)
                assert z is not None and z.vector==base.field and not z.execution_permitted;rr['exact']+=1
                other=origins['common' if mode!='common' else 'independent']
                assert resolve_origin(a,other,p,req,cg,tg,expected_receipt=p.digest(),expected_origin=other.digest(),min_roots=2,**kw) is None;rr['changed_origin_rejected']+=1
    return dict(seed=seed,eligible=len(qrows),modes=res)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151,180101,180111,180121,180131,180141,180151):
        z=run(seed,events,users,ids,rep,grammar,lexical);rows.append(z);print(seed,z['modes'],flush=True)
    a.out.write_text(json.dumps(dict(scope='origin dependence controls: provenance mapping simulated; actual observed HAPT frames; hidden shared origin remains unidentifiable',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
