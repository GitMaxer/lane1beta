"""G10 equal native 64D role widths: calibrated stereographic vs FPE.
Actual HAPT descriptors, participant disjoint and one entire activity omitted.
Synthetic component source events, no semantic or real native neuron claim.
"""
import argparse,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from ..goa_orange_reading.benchmark_hapt import load,calibrated_threshold,quality
from ..goa_orange_reading.reading import LocalPhaseChart,LocalReadingSession
from .sphere_lift import StereographicRoles
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event,ROLES


def run(path):
    obs=load(path);rows=[]
    for seed,unknown in ((10039,7),(10061,9),(10079,12)):
        rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1]for r in obs)));fitu=set(users[:12]);calu=set(users[12:19]);heldu=set(users[19:]);fit=[r for r in obs if r[1]in fitu and r[2]!=unknown];cal=[r for r in obs if r[1]in calu];held=[r for r in obs if r[1]in heldu]
        x=np.stack([r[3]for r in fit]);mean=x.mean(0);std=np.maximum(x.std(0),1e-6)
        standard=lambda r:(r[3]-mean)/std
        fitx=np.stack([standard(r)for r in fit]);norm=np.maximum(np.median(np.linalg.norm(fitx,axis=-1),axis=0),1e-6);flat=fitx.reshape(len(fit),-1)
        lay=Layout(width=256);lookup={r[0]:r[2]for r in fit};base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32)for d in lay.roles))
        def metric(name,factor):
            if name=='sphere':
                model=StereographicRoles(lay,tuple(norm*factor));return lambda r:model.lift(standard(r)),24
            chart=LocalPhaseChart.gaussian(lay,8,seed+810,bandwidth=np.sqrt(8.)*factor)
            def f(r):
                c=base
                for i,k in enumerate(ROLES):c=chart.orient(c,standard(r)[i],(k,))
                return c
            return f,chart.logical_bytes
        def build(name,factor):
            encode,extra=metric(name,factor);bank=NativeKnowledgeCore(8,lay,capacity=len(fit),seed=seed)
            for i,r in enumerate(fit):
                c=encode(r);zone=i%8;a=bank.plan(c,[float(k==zone)for k in range(8)],[0.]*8,[.5]*4,1,adaptive=False)
                assert bank.acquire(r[0],c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True))
            session=LocalReadingSession(bank)
            def query(r):
                c=encode(r);a=bank.plan(c,[1.]*8,[0.]*8,[.5]*4,8,adaptive=False);hit=session.read(c,a,threshold=-1.,limit=1).hits[0];return hit.score,lookup[hit.page.key]
            return query,bank.page_bytes,extra
        def calibrate(fn):
            out=[fn(r)for r in cal];scores,pred=zip(*out);truth=[r[2]for r in cal];t=calibrated_threshold(scores,pred,truth,unknown);q=quality([(r[1],r[2],p if s>=t else None)for r,(s,p)in zip(cal,out)],unknown);u=.5*(q['correct_known']/q['known']+q['refused_unknown']/q['unknown']);return t,u,q
        for name in ('sphere','fpe','raw-euclidean'):
            candidates=[]
            if name=='raw-euclidean':
                def query(r):
                    d=np.sum((flat-standard(r).reshape(-1))**2,axis=1);j=int(np.argmin(d));return float(np.exp(-d[j]/(2.*24.))),fit[j][2]
                t,u,q=calibrate(query);candidates.append((u,1.,t,query,flat.nbytes,0,q))
            else:
                for fac in (.5,1.,2.):
                    query,pb,extra=build(name,fac);t,u,q=calibrate(query);candidates.append((u,fac,t,query,pb,extra,q))
            u,fac,t,fn,pb,extra,cq=max(candidates,key=lambda v:(v[0],-abs(np.log(v[1]))));tim=[];res=[];top=[]
            for r in held:
                start=perf_counter();s,p=fn(r);tim.append((perf_counter()-start)*1000);res.append((r[1],r[2],p if s>=t else None));top.append((r[1],r[2],p))
            rows.append(dict(seed=seed,unknown=unknown,method=name,chosen_factor=fac,fit_people=sorted(map(int,fitu)),cal_people=sorted(map(int,calu)),held_people=sorted(map(int,heldu)),fit_pages=len(fit),cal= cq,cal_choices=[dict(factor=v[1],utility=v[0],threshold=v[2])for v in candidates],threshold=t,held=quality(res,unknown),known_top1=quality(top,unknown)['correct_known'],page_bytes=pb,encoder_numeric_bytes=extra,median_query_ms=median(tim)))
    summary={}
    for name in ('sphere','fpe','raw-euclidean'):
        rr=[r for r in rows if r['method']==name];summary[name]={k:sum(r['held'][k]for r in rr)for k in ('n','known','unknown','correct_known','wrong_known','refused_known','false_unknown','refused_unknown')};summary[name]['known_top1']=sum(r['known_top1']for r in rr);summary[name]['median_query_ms']=median(r['median_query_ms']for r in rr)
    return dict(caveat='Actual HAPT physical descriptors; 3 new participant-split seeds and held entire class, same native layouts, identical page payload for sphere/FPE and same CAL scale search budget; raw Euclidean memory below native page budget; synthetic component source events, not native spike or semantic evidence. FIT standardization common. Sphere extra 24 byte scale; FPE extra phase spectrum. Subjects recur across splits.',source='https://doi.org/10.24432/C54G7M',summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.hapt),indent=2))
