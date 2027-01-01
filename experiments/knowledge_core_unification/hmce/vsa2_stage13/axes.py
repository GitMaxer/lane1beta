"""64 canonical sensor regions; disjoint cross-lens qualification and fresh panel."""
import argparse,json,itertools
from collections import Counter
from pathlib import Path
import numpy as np
from ..vsa2_stage7.axis_corpus import rows,UNKNOWN
from ..vsa2_stage7.axis_coverage import field,identity,packet,LOCATION,PRED
from ..vsa2_stage10.axis_fresh import TEXT,FRESH_UNKNOWN
from ..vsa2_stage11.axis_panel import PAIRS
from ..vsa2_stage11 import microzones as mz
from ..vsa2_stage12.axes64 import views
from ..vsa2_stage12.geometry import TypedCharts
from ..vsa2_stage12.semantic import make
from ..vsa2_stage7.physical import clock
from ..schema import LABELS,AXES
from ...hkb.body import KnowledgeBody
from ...hkb.superposition import Memory
from ...hkb.content_search import search
from ...global_merge.experience_core import ExperienceCore
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ..vsa2_stage3.native_input import ROOT
from .axis_fresh import TEXT as NEW,UNKNOWN as NEW_UNKNOWN

SPEC=(('stock_native','stock','native'),('hmt_native','hmt','native'),('stock_hybrid','stock','hybrid'),('hmt_hybrid','hmt','hybrid'),('pair_hybrid','pair','hybrid'))
PRI=('stock_hybrid','pair_hybrid','hmt_hybrid','stock_native','hmt_native')
FAMILIES=(('stock_native','stock_hybrid'),('hmt_native','hmt_hybrid'))

def accepts(i,lenses,active,guard=False):
    if not all(i in active[k] for k in lenses):return False
    if guard and len(lenses)==1:
        family=next((x for x in FAMILIES if lenses[0] in x),())
        opposite=tuple(k for x in FAMILIES if x!=family for k in x)
        if any(set(active[k])-{i} for k in opposite):return False
    return True

def choose_policy(cal,options,guard=False):
    out={};support={}
    for i in range(64):
        good=[]
        for ks in options:
            hits=[y==i for y,active in cal if accepts(i,ks,active,guard)]
            if hits and all(hits):good.append((len(hits),len(ks),-sum(PRI.index(k) for k in ks),ks))
        if good:
            x=max(good);out[i]=x[-1];support[i]=x[0]
    return out,support

def run(seed,fp):
    c=make(seed)
    try:
        start=clock(c);dev=[]
        def add(i,p,t):
            o,v=views(c,t);dev.append((i,p,o,v))
        for i,j,p,t in rows():add(i,('cal_a' if j==2 else 'cal_b') if p=='cal' else p,t)
        for i,(a,b) in enumerate(PAIRS):add(i,'fit',a);add(i,'held_new',b)
        for i,t in enumerate(TEXT):add(i,'held_prior_fresh',t)
        for j,t in enumerate(UNKNOWN):add(-1,'cal_a_unknown' if j<4 else 'cal_b_unknown' if j<8 else 'held_unknown',t)
        for t in FRESH_UNKNOWN:add(-1,'held_unknown_fresh',t)
        for i,t in enumerate(NEW):add(i,'held_stage13',t)
        for t in NEW_UNKNOWN:add(-1,'held_stage13_unknown',t)
        assert len(dev)==len({o['pin'] for i,p,o,v in dev})==608
        charts=TypedCharts([((field(i),None,None,None),{'head':v['stock']['whole']}) for i,p,o,v in dev if p=='fit'])
        assert set(charts.centers)==set(range(64))
        owner=ExperienceCore(KnowledgeBody('hmce13-axis',['sensor']+[identity(i) for i in range(64)],{PRED:('concept','descriptor')},deep_limit=2048),'axis13-owner',scope=LOCATION[0])
        writes=owner.revise(tuple(packet(i,0,o) for i,p,o,v in dev if p=='fit'),expected_digest=owner.digest());assert len(writes)==192
        pin=owner.digest();_,body=owner.views();mem={w:Memory.acquire(body,(PRED,),width=w,seed=seed) for w in (256,512)}
        for i in range(64):
            for m in mem.values():
                st,g=m.recover((*LOCATION,PRED,'concept',identity(i),'descriptor'));assert st=='recovered' and g.rows==field(i).rows
        models={}
        for cohort in ('full','split'):
            models[cohort]={}
            for name,lens,mode in SPEC:
                a=[(i,p,o,v[lens]) for i,p,o,v in dev if cohort=='full' or p=='fit' or p.startswith('cal_a')]
                models[cohort][name]=mz.fit(a,mode,True,'adaptive')
                print(seed,'axis',cohort,name,sum(x is not None for x in models[cohort][name][1]),flush=True)
        def active(v,cohort):
            return {k:tuple(mz.read(models[cohort][k],v[lens],mode)[1]) for k,lens,mode in SPEC}
        # Stage12 baseline uses both calibration blocks; new policy's regions
        # only see A. B is independent qualification of the admission rules.
        fullcal=[(i,active(v,'full')) for i,p,o,v in dev if p.startswith('cal')]
        splitcal=[(i,active(v,'split')) for i,p,o,v in dev if p.startswith('cal_b')]
        prior={};prior_sup={}
        for i in range(64):
            vals=[]
            for k in PRI:
                r=models['full'][k][1][i]
                if r is None:continue
                hits=[y==i for y,aa in fullcal if i in aa[k]]
                if hits and all(hits):vals.append((len(hits),-len(r[5]),-len(r[6]),-PRI.index(k),k))
            if vals:
                best=max(vals);prior[i]=(best[-1],);prior_sup[i]=best[0]
        pairs=list(itertools.product(*FAMILIES))
        cross,cs=choose_policy(splitcal,pairs)
        guarded,gs=choose_policy(splitcal,pairs+[(k,) for f in FAMILIES for k in f],guard=True)
        print(seed,'axis calibrated',len(prior),len(cross),len(guarded),flush=True)
        arms={name:Counter() for name in ('stock_full','stage12_adaptive','split_cross','split_guarded')}
        splits={k:{} for k in arms};domains={k:{g:Counter() for g in AXES} for k in arms}
        for i,p,o,v in dev:
            if not p.startswith('held'):continue
            av=active(v,'full');bv=active(v,'split')
            candidates={'stock_full':list(av['stock_hybrid']),
                'stage12_adaptive':[k for k,ls in prior.items() if accepts(k,ls,av)],
                'split_cross':[k for k,ls in cross.items() if accepts(k,ls,bv)],
                'split_guarded':[k for k,ls in guarded.items() if accepts(k,ls,bv,True)]}
            for name,aa in candidates.items():
                y=aa[0] if len(aa)==1 else None
                if y is not None:
                    r=[search(a,LOCATION,PRED,'concept','descriptor',field(y),min_coverage=1.,max_score=.01) for a in mem.values()]
                    assert r[0].candidate==r[1].candidate and not any(x.execution_permitted for x in r)
                    if r[0].candidate is None:y=None
                cat='correct' if y==i and i>=0 else 'wrong' if y is not None and i>=0 else 'refused' if i>=0 else 'unknown_admit' if y is not None else 'unknown_refused'
                arms[name][cat]+=1;arms[name]['ambiguous']+=len(aa)>1;splits[name].setdefault(p,Counter())[cat]+=1
                if i>=0:
                    g=next(g for g,ls in AXES.items() if LABELS[i] in ls);domains[name][g][cat]+=1
                fp.write(json.dumps(dict(seed=seed,track='axis',arm=name,primary=i,predicted=y,partition=p,admissions=aa))+'\n')
        policies={k:dict(qualified=len(v),axis_policy=[dict(dimension=i,label=LABELS[i],lenses=v.get(i),support=sup.get(i,0)) for i in range(64)])
                  for k,v,sup in (('stage12_adaptive',prior,prior_sup),('split_cross',cross,cs),('split_guarded',guarded,gs))}
        policies['stock_full']=dict(qualified=sum(r is not None for r in models['full']['stock_hybrid'][1]))
        result={k:dict(counts=dict(v),splits={p:dict(x) for p,x in splits[k].items()},domains={g:dict(x) for g,x in domains[k].items()},**policies[k]) for k,v in arms.items()}
        for k,r in result.items():print(seed,'axis held',k,r['counts'],r['splits'].get('held_stage13'),flush=True)
        assert owner.digest()==pin and clock(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(dev),source_writes=len(writes),typed_charts=64,dual_recovery=64,arms=result,owner_unchanged=True,clock_unchanged=True)
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
