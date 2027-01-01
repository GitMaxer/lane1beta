"""64 independent typed microzone charts; stock/HMT sensor lens ablation.
HMT coordinates never replace learned stock router weights. This is native
input and dual-HKB qualification, not end-to-end physical testing of 64 axes.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from ..vsa2_stage7.axis_corpus import rows,UNKNOWN
from ..vsa2_stage7.axis_coverage import field,identity,packet,LOCATION,PRED
from ..vsa2_stage10.axis_geometry import features,feature,WINDOWS
from ..vsa2_stage10.axis_fresh import TEXT,FRESH_UNKNOWN
from ..vsa2_stage11.axis_panel import PAIRS
from ..vsa2_stage11 import microzones as mz
from ..schema import LABELS,AXES
from ..vsa2_stage7.physical import clock
from ...hkb.body import KnowledgeBody
from ...hkb.superposition import Memory
from ...hkb.content_search import search
from ...global_merge.experience_core import ExperienceCore
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ..vsa2_stage3.native_input import ROOT
from .semantic import make
from .geometry import unit,TypedCharts

def views(c,t):
    o,v=features(c,t);ids=o['ids'];h=c.vsa_encoder.compile_harmonic_microzones(ids).flat.astype(float);n=len(ids)
    spans={'whole':np.arange(n),'left':np.arange(max(1,n//2)),'right':np.arange(n//2,n),'middle':np.arange(n//4,max(n//4+1,3*n//4))}
    hmt={k:(unit(h[ix].mean(0)),v[k][1]) for k,ix in spans.items()}
    paired={k:(np.r_[v[k][0],hmt[k][0]]/np.sqrt(2.),v[k][1]) for k in WINDOWS}
    return o,{'stock':v,'hmt':hmt,'pair':paired}

def one(model,v,mode,i):
    models,rs=model;r=rs[i]
    if r is None:return False
    w,s,m,rad,shape,p,e=r;x,a,_,_=models[w];q=feature(v[w],mode);z=q@x.T@a
    return bool(z[i]>=s and z[i]-np.max(np.delete(z,i))>=m and mz.distances(q,p,e)[0]<=rad)

def run(seed,fp):
    c=make(seed)
    try:
        start=clock(c);dev=[]
        def add(i,p,t):
            o,v=views(c,t);dev.append((i,p,o,v))
        for i,j,p,t in rows():add(i,p,t)
        for i,(a,b) in enumerate(PAIRS):add(i,'fit',a);add(i,'held_new',b)
        for i,t in enumerate(TEXT):add(i,'held_prior_fresh',t)
        for j,t in enumerate(UNKNOWN):add(-1,'cal_unknown' if j<8 else 'held_unknown',t)
        for t in FRESH_UNKNOWN:add(-1,'held_unknown_fresh',t)
        assert len(dev)==len({o['pin'] for i,p,o,v in dev})==536
        charts=TypedCharts([((field(i),None,None,None),{'head':v['stock']['whole']}) for i,p,o,v in dev if p=='fit'])
        assert set(charts.centers)==set(range(64))
        norm_errors=[];changes=[]
        for i in range(64):
            a=charts.transport(field(i),0.);b=charts.transport(field(i),.25)
            norm_errors.append(abs(float(b@b)-1.));changes.append(float(np.linalg.norm(b-a)))
        owner=ExperienceCore(KnowledgeBody('hmce12-axis',['sensor']+[identity(i) for i in range(64)],{PRED:('concept','descriptor')},deep_limit=2048),'axis12-owner',scope=LOCATION[0])
        writes=owner.revise(tuple(packet(i,0,o) for i,p,o,v in dev if p=='fit'),expected_digest=owner.digest());assert len(writes)==192
        pin=owner.digest();_,body=owner.views();mem={w:Memory.acquire(body,(PRED,),width=w,seed=seed) for w in (256,512)}
        for i in range(64):
            for m in mem.values():
                st,g=m.recover((*LOCATION,PRED,'concept',identity(i),'descriptor'));assert st=='recovered' and g.rows==field(i).rows
        spec=(('stock_native','stock','native'),('hmt_native','hmt','native'),('stock_hybrid','stock','hybrid'),('hmt_hybrid','hmt','hybrid'),('pair_hybrid','pair','hybrid'))
        models={};descr={}
        for name,lens,mode in spec:
            a=[(i,p,o,v[lens]) for i,p,o,v in dev];models[name]=mz.fit(a,mode,True,'adaptive');descr[name]=(lens,mode)
            print(seed,'axis fit',name,sum(x is not None for x in models[name][1]),flush=True)
        # One calibrated lens/shape per canonical axis, based solely on its
        # own cal support. No test-label selection. Tie prefer stock hybrid.
        pri=('stock_hybrid','pair_hybrid','hmt_hybrid','stock_native','hmt_native')
        choices={};cal_support={}
        for i in range(64):
            vals=[]
            for name in pri:
                lens,mode=descr[name];r=models[name][1][i]
                if r is None:continue
                ok=[k==i for k,p,o,v in dev if p.startswith('cal') and one(models[name],v[lens],mode,i)]
                if ok and all(ok):vals.append((len(ok),-len(r[5]),-len(r[6]),-pri.index(name),name))
            if vals:
                best=max(vals);choices[i]=best[-1];cal_support[i]=best[0]
        arms={}
        for name in [x[0] for x in spec]+['per_axis_adaptive']:
            ct=Counter();split={};per_axis={i:Counter() for i in range(64)}
            for i,p,o,v in dev:
                if not p.startswith('held'):continue
                if name=='per_axis_adaptive':
                    active=[k for k,sel in choices.items() if one(models[sel],v[descr[sel][0]],descr[sel][1],k)];y=active[0] if len(active)==1 else None
                else:
                    lens,mode=descr[name];y,active=mz.read(models[name],v[lens],mode)
                if y is not None:
                    r=[search(a,LOCATION,PRED,'concept','descriptor',field(y),min_coverage=1.,max_score=.01) for a in mem.values()]
                    assert r[0].candidate==r[1].candidate and not any(x.execution_permitted for x in r)
                    if r[0].candidate is None:y=None
                cat='correct' if y==i and i>=0 else 'wrong' if y is not None and i>=0 else 'refused' if i>=0 else 'unknown_admit' if y is not None else 'unknown_refused'
                ct[cat]+=1;ct['ambiguous']+=len(active)>1;split.setdefault(p,Counter())[cat]+=1
                if i>=0:per_axis[i][cat]+=1
                fp.write(json.dumps(dict(seed=seed,track='axis64',arm=name,primary=i,predicted=y,partition=p,admissions=active))+'\n')
            if name=='per_axis_adaptive':rs=[models[v][1][k] for k,v in choices.items()]
            else:rs=[r for r in models[name][1] if r is not None]
            assert all(sum(v.values())==3 for v in per_axis.values())
            domains={k:dict(sum((per_axis[i] for i,l in enumerate(LABELS) if l in vs),Counter())) for k,vs in AXES.items()}
            arms[name]=dict(counts=dict(ct),splits={k:dict(v) for k,v in split.items()},domains=domains,qualified=len(rs),geometry=dict(Counter(r[4] for r in rs)),vertices=sum(len(r[5]) for r in rs),edges=sum(len(r[6]) for r in rs),sensor_region_bytes=sum(r[5].nbytes+16*len(r[6]) for r in rs))
            print(seed,'axis held',name,arms[name]['counts'],flush=True)
        assert owner.digest()==pin and clock(c)==start
        axis_policy=[]
        for i,label in enumerate(LABELS):
            k=choices.get(i);r=None if k is None else models[k][1][i]
            axis_policy.append(dict(dimension=i,label=label,lens=k,cal_support=cal_support.get(i,0),shape=None if r is None else r[4],vertices=0 if r is None else len(r[5]),edges=0 if r is None else len(r[6])))
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(dev),codec_events=sum(o['codec_events'] for i,p,o,v in dev),source_writes=len(writes),dual_recovery=64,typed_charts=len(charts.centers),chart_changed=sum(x>1e-8 for x in changes),max_chart_norm_error=max(norm_errors),allocation={w:m.allocation() for w,m in mem.items()},choices=dict(Counter(choices.values())),axis_policy=axis_policy,arms=arms,owner_unchanged=True,clock_unchanged=True)
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
