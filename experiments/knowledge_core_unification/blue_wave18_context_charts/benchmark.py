"""Fresh actual HKB owners, independent source groups and held contexts."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME,ROLES,paired,read_packet
from ..hkb.body import KnowledgeBody
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_hypergraph.hypergraph import observations
from .charts import fit,infer

def fixture(seed,kind,n=96,t=32,g=32,h=48):
    rng=np.random.default_rng(seed);st=rng.permutation(6);N=n+t+g+h;xs=[]
    for c in range(3):
        x=rng.integers(0,3,size=(N,6))
        if kind!='null':
            a,b,d=st[:3];j,k,l=st[3:]
            x[:,d]=(x[:,a]+x[:,b]+(c if kind in ('shift','partial')else 0))%3
            x[:,l]=(x[:,j]+x[:,k]+(c if kind=='shift'else 0))%3
            # Fixed noise from source world, not algorithm. Independent per context.
            for f in (d,l):
                bad=rng.random(N)<.10;x[bad,f]=(x[bad,f]+rng.integers(1,3,size=bad.sum()))%3
        xs.append(x)
    names=[f"source-{i:08x}"for i in rng.permutation(3*N)]
    places=[(HOME[0],f'context-{c}',HOME[2])for c in range(3)]
    def make(real):
        ids=[names[c*N+i]for c in range(3)for i in (range(n+t+g)if real else range(n+t+g,N))]
        b=KnowledgeBody('context-world',ids+['sensor'],{'sense':ROLES},deep_limit=4096);out=[]
        for c,place in enumerate(places):
            q=[]
            for i in (range(n+t+g)if real else range(n+t+g,N)):
                who=names[c*N+i];state={f:tuple(float(j==int(z))for j in range(3))for f,z in zip(FACETS,xs[c][i])}
                part='fit'if i<n else 'validate'
                for k in ('a','b'):b.write(paired('event-'+who,who+'-'+k,part,who,'sense','sensor',{},state,place=place))
                q.append(read_packet(who,place=place))
            out.append((tuple(q[:n]),tuple(q[n:n+t]),tuple(q[n+t:]))if real else tuple(q))
        return ExperienceCore(b,'context-world',scope=HOME[0]),tuple(out)
    owner,cohorts=make(True);held,H=make(False);return owner,cohorts,held,H,st

def run(seed,kind,n=96,t=32,g=32,h=48):
    begin=time.monotonic();owner,C,held,H,st=fixture(seed,kind,n,t,g,h);models,audit=fit(owner,C,FACETS);stats={k:dict(correct=0,total=0,refused=0,nll=0.,admitted_correct=0,admitted_refused=0)for k in models};per=[]
    for c,Q in enumerate(H):
        rows=observations(held,Q,FACETS,'validate');ss={k:dict(correct=0,total=0,refused=0,nll=0.)for k in models}
        for j,r in enumerate(rows):
            z=(j*5+seed)%len(FACETS);target=FACETS[z];cue={f:v for i,(f,v)in enumerate(zip(FACETS,r.labels))if i!=z}
            for k,m in models.items():
                status,p=infer(owner,m,cue,target,r.location,diagnostic=True)
                for s in (stats[k],ss[k]):
                    s['total']+=1;s['correct']+=int(p is not None and np.argmax(p)==r.labels[z]);s['refused']+=int(p is None);s['nll']-=math.log(1/3 if p is None else float(p[r.labels[z]]))
                s=stats[k];status2,p2=infer(owner,m,cue,target,r.location)
                s['admitted_correct']+=int(p2 is not None and np.argmax(p2)==r.labels[z]);s['admitted_refused']+=int(p2 is None)
        per.append(ss)
    # Unknown context always refuses despite a valid cue.
    first=models['adaptive'];assert infer(owner,first,{},FACETS[0],('lab','unknown',7,'sense','agent','patient'))[0]=='unknown_context'
    return dict(seed=seed,kind=kind,fit=n,tune=t,guard=g,held=h,order=st.tolist(),owner=owner.digest(),source_pin=first.source_pin,shared_theta=first.topology,actual_hkb_sources=2*3*(n+t+g+h),charts_qualified=list(first.qualified),guard_metrics=audit,held_diagnostic=stats,held_per_context=per,native_ticks=0,seconds=time.monotonic()-begin)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();rows=[]
    for seed in ((15101,)if a.quick else (15101,15107,15121,15131,15137,15139)):
        for k in ('shared','shift','partial','null'):
            r=run(seed,k);rows.append(r);a.out.write_text(json.dumps(rows,indent=2));print(seed,k,r['charts_qualified'],{k:(v['correct'],v['refused'],round(v['nll'],2))for k,v in r['held_diagnostic'].items()},flush=True)
